"""Fail-closed aggregation for per-scenario native scorecards.

The scorecard consumes already-produced capacity and native-run evidence.  It
does not infer a sweep contract, choose an anchor, or average scenarios.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any


STRATEGIES = ("lru", "regret2_two", "regret2_three")

_CAPACITY_KEYS = {
    "lru": ("lru",),
    "regret2_two": ("regret2_two", "two_expert"),
    "regret2_three": ("regret2_three", "three_expert"),
}
_BOUNDARY_VALUE_KEYS = ("max_passing", "boundary", "value", "absolute")
_RESOURCE_FIELDS = {
    "process_tree": (
        "cpu_time_s",
        "cpu_cores_mean",
        "rss_peak_bytes",
        "rss_delta_bytes",
        "read_bytes",
        "write_bytes",
    ),
    "gpu_process_memory": ("memory_peak_bytes", "memory_delta_bytes"),
}
_COMMON_RUN_CONTRACT_FIELDS = (
    "trace_path",
    "manifest_path",
    "manifest_point_id",
    "model_path",
    "request_rate",
    "gpu_blocks",
    "cpu_gb",
    "ssd_gb",
    "block_size",
    "max_model_len",
    "max_concurrency",
    "gpu_memory_utilization",
    "served_model_name",
    "model_route",
    "server_arg",
    "store_admission_mode",
    "regret2_selection_semantics",
    "regret2_loss_semantics",
    "ssd_last_copy_admission",
    "promotion_destructive_threshold_blocks",
)
_IDENTITY_FIELDS = (
    "family",
    "situation",
    "anchor",
    "grid",
    "trace_fingerprint",
    "data_plane_fingerprint",
    "score_windows",
)
_MISSING = object()


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, TypeError, ValueError):
        return False


def _is_present(value: Any) -> bool:
    if value is _MISSING:
        return False
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, Mapping):
        return bool(value)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return bool(value)
    return True


def _same(left: Any, right: Any) -> bool:
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


def _append_reason(reasons: list[str], reason: str) -> None:
    if reason not in reasons:
        reasons.append(reason)


def _valid_scenario_id(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _details(value: Any) -> tuple[str, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return ()
    return tuple(item for item in value if isinstance(item, str) and item)


def _nested(source: Any, *path: str) -> Any:
    value = source
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            return _MISSING
        value = value[key]
    return value


def _relative(value: Any, denominator: Any) -> float | None:
    if not _is_number(value) or not _is_number(denominator) or float(denominator) == 0:
        return None
    return float(value) / float(denominator) - 1.0


def _factor(value: Any, denominator: Any) -> float | None:
    if not _is_number(value) or not _is_number(denominator) or float(denominator) == 0:
        return None
    return float(value) / float(denominator)


def _comparison_metric(values: Mapping[str, Any]) -> dict[str, Any]:
    lru = values.get("lru")
    two = values.get("regret2_two")
    return {
        "absolute": {strategy: values.get(strategy) for strategy in STRATEGIES},
        "vs_lru_relative": {
            strategy: _relative(values.get(strategy), lru)
            for strategy in STRATEGIES
        },
        "vs_regret2_two_relative": {
            strategy: _relative(values.get(strategy), two)
            for strategy in STRATEGIES
        },
    }


def _effective_context(boundaries: Mapping[str, Any]) -> dict[str, Any]:
    lru = boundaries.get("lru")
    two = boundaries.get("regret2_two")
    return {
        "absolute": {strategy: boundaries.get(strategy) for strategy in STRATEGIES},
        "vs_lru_factor": {
            strategy: _factor(boundaries.get(strategy), lru)
            for strategy in STRATEGIES
        },
        "vs_regret2_two_factor": {
            strategy: _factor(boundaries.get(strategy), two)
            for strategy in STRATEGIES
        },
    }


def _capacity_value(contract: Mapping[str, Any], key: str) -> Any:
    if key in contract:
        return contract[key]
    if key == "grid":
        return _nested(contract, "axis_definition", "grid")
    if key in {"trace_fingerprint", "data_plane_fingerprint"}:
        return _nested(contract, "arm_contract", key)
    return _MISSING


def _capacity_identity(
    capacity_sweep: Any, scenario_id: Any, reasons: list[str]
) -> dict[str, Any] | None:
    if not isinstance(capacity_sweep, Mapping):
        _append_reason(reasons, "capacity_sweep_missing")
        return None

    valid = True
    schema = capacity_sweep.get("schema_version", _MISSING)
    if not _is_present(schema):
        _append_reason(reasons, "capacity_sweep_schema_missing")
        valid = False
    elif not (
        isinstance(schema, str)
        and schema.startswith("saver.")
        and "capacity" in schema
    ):
        _append_reason(reasons, "capacity_sweep_schema_invalid")
        valid = False
    qualification = capacity_sweep.get("qualification", _MISSING)
    qualified = capacity_sweep.get("qualified", _MISSING)
    schema_qualified = qualified is True or (
        isinstance(qualification, Mapping)
        and qualification.get("valid") is True
        and qualification.get("qualified", True) is True
    )
    if not schema_qualified:
        _append_reason(reasons, "capacity_sweep_unqualified")
        valid = False

    identity: dict[str, Any] = {}
    for field in _IDENTITY_FIELDS:
        value = _capacity_value(capacity_sweep, field)
        if not _is_present(value):
            _append_reason(reasons, f"capacity_sweep_{field}_missing")
            valid = False
        else:
            identity[field] = value

    situation = identity.get("situation", _MISSING)
    for field in (
        "family",
        "situation",
        "trace_fingerprint",
        "data_plane_fingerprint",
    ):
        value = identity.get(field, _MISSING)
        if value is not _MISSING and not (
            isinstance(value, str) and bool(value.strip())
        ):
            _append_reason(reasons, f"capacity_sweep_{field}_invalid")
            valid = False
    if situation is not _MISSING and not _same(situation, scenario_id):
        _append_reason(reasons, "capacity_sweep_situation_mismatch")
        valid = False
    anchor = identity.get("anchor", _MISSING)
    grid = identity.get("grid", _MISSING)
    if anchor is not _MISSING and (
        not _is_number(anchor) or float(anchor) <= 0
    ):
        _append_reason(reasons, "capacity_sweep_anchor_invalid")
        valid = False
    if grid is not _MISSING and (
        not isinstance(grid, Sequence) or isinstance(grid, (str, bytes))
    ):
        _append_reason(reasons, "capacity_sweep_grid_invalid")
        valid = False
    elif grid is not _MISSING and (
        not grid
        or any(not _is_number(point) or float(point) <= 0 for point in grid)
        or len({float(point) for point in grid}) != len(grid)
    ):
        _append_reason(reasons, "capacity_sweep_grid_invalid")
        valid = False
    elif anchor is not _MISSING and grid is not _MISSING and not any(
        _same(anchor, point) for point in grid
    ):
        _append_reason(reasons, "capacity_sweep_anchor_not_in_grid")
        valid = False
    windows = identity.get("score_windows", _MISSING)
    if windows is not _MISSING and (
        not isinstance(windows, Sequence)
        or isinstance(windows, (str, bytes))
        or not windows
        or not all(
            isinstance(window, str) and bool(window.strip()) for window in windows
        )
        or len(set(windows)) != len(windows)
    ):
        _append_reason(reasons, "capacity_sweep_score_windows_invalid")
        valid = False
    return identity if valid and len(identity) == len(_IDENTITY_FIELDS) else None


def _adapt_strategy_mapping(
    source: Any, kind: str, reasons: list[str]
) -> dict[str, Any]:
    if not isinstance(source, Mapping):
        for strategy in STRATEGIES:
            _append_reason(reasons, f"missing_strategy:{strategy}")
            _append_reason(reasons, f"missing_{kind}:{strategy}")
        return {}
    adapted: dict[str, Any] = {}
    for strategy, aliases in _CAPACITY_KEYS.items():
        present = [alias for alias in aliases if alias in source]
        if not present:
            _append_reason(reasons, f"missing_strategy:{strategy}")
            _append_reason(reasons, f"missing_{kind}:{strategy}")
        elif len(present) > 1:
            _append_reason(reasons, f"duplicate_{kind}:{strategy}")
        else:
            adapted[strategy] = source[present[0]]
    return adapted


def _evidence_contract(wrapper: Mapping[str, Any], payload: Mapping[str, Any]) -> Any:
    for source in (wrapper, payload):
        evidence = source.get("scenario_evidence")
        if isinstance(evidence, Mapping):
            return evidence
        metadata = source.get("metadata")
        if isinstance(metadata, Mapping) and isinstance(
            metadata.get("scenario_evidence"), Mapping
        ):
            return metadata["scenario_evidence"]

    for source in (wrapper, payload):
        manifest = source.get("manifest")
        if not isinstance(manifest, Mapping):
            continue
        contract = manifest.get("capacity_experiment")
        run_contract = payload.get("run_contract")
        point_id = manifest.get("point_id", _MISSING)
        expected_point = (
            run_contract.get("manifest_point_id", _MISSING)
            if isinstance(run_contract, Mapping)
            else _MISSING
        )
        if (
            isinstance(contract, Mapping)
            and _is_present(point_id)
            and _is_present(expected_point)
            and _same(point_id, expected_point)
            and _same(contract.get("value", _MISSING), contract.get("anchor", _MISSING))
        ):
            return contract
    return _MISSING


def _validate_evidence(
    evidence: Any,
    expected: Mapping[str, Any] | None,
    label: str,
    reasons: list[str],
) -> bool:
    if not isinstance(evidence, Mapping):
        _append_reason(reasons, f"scenario_evidence_missing:{label}")
        return False
    if expected is None:
        return False
    valid = True
    for field in _IDENTITY_FIELDS:
        observed = _capacity_value(evidence, field)
        if not _is_present(observed):
            _append_reason(reasons, f"scenario_evidence_{field}_missing:{label}")
            valid = False
        elif not _same(observed, expected[field]):
            _append_reason(reasons, f"scenario_evidence_{field}_mismatch:{label}")
            valid = False
    return valid


def _extract_boundaries(
    capacity_boundaries: Any,
    identity: Mapping[str, Any] | None,
    reasons: list[str],
) -> dict[str, Any]:
    adapted = _adapt_strategy_mapping(
        capacity_boundaries, "capacity_boundary", reasons
    )
    values = {strategy: None for strategy in STRATEGIES}
    grid = identity.get("grid", ()) if identity is not None else ()
    for strategy in STRATEGIES:
        boundary = adapted.get(strategy)
        if not isinstance(boundary, Mapping):
            if boundary is not None:
                _append_reason(reasons, f"capacity_boundary_invalid:{strategy}")
            continue
        evidence_valid = _validate_evidence(
            boundary.get("scenario_evidence", _MISSING),
            identity,
            f"boundary:{strategy}",
            reasons,
        )
        confirmed = boundary.get("confirmed", _MISSING)
        if confirmed is _MISSING:
            _append_reason(reasons, f"capacity_boundary_confirmation_missing:{strategy}")
        elif confirmed is not True:
            _append_reason(reasons, f"capacity_boundary_unconfirmed:{strategy}")
        value = next(
            (boundary[key] for key in _BOUNDARY_VALUE_KEYS if key in boundary),
            _MISSING,
        )
        if value is _MISSING:
            _append_reason(reasons, f"capacity_boundary_value_missing:{strategy}")
        elif not _is_number(value) or float(value) <= 0:
            _append_reason(reasons, f"capacity_boundary_value_invalid:{strategy}")
        elif identity is not None and not any(_same(value, point) for point in grid):
            _append_reason(reasons, f"capacity_boundary_not_in_grid:{strategy}")
        elif confirmed is True and identity is not None and evidence_valid:
            values[strategy] = value
    return values


def _unwrap_native_result(value: Any) -> tuple[Any, Any]:
    if not isinstance(value, Mapping):
        return value, value
    payload = value.get("result")
    if isinstance(payload, Mapping):
        return value, payload
    return value, value


def _validate_strategy_contract(
    strategy: str,
    payload: Mapping[str, Any],
    run_contract: Any,
    reasons: list[str],
) -> None:
    expected_policy = "lru" if strategy == "lru" else "regret2"
    if payload.get("policy") != expected_policy:
        _append_reason(reasons, f"native_policy_mismatch:{strategy}")
    if not isinstance(run_contract, Mapping):
        return
    mode = run_contract.get("expected_recovery_mode", _MISSING)
    risk = run_contract.get("expected_recovery_online_risk_budget", _MISSING)
    prior = run_contract.get("regret2_third_expert_prior", _MISSING)
    if strategy == "regret2_two":
        if mode not in {"off", "disabled"}:
            _append_reason(reasons, "two_expert_recovery_mode_invalid")
        if not _is_number(risk) or float(risk) != 0:
            _append_reason(reasons, "two_expert_risk_budget_invalid")
        if not _is_number(prior) or float(prior) != 0:
            _append_reason(reasons, "two_expert_third_prior_invalid")
    elif strategy == "regret2_three":
        if mode != "online":
            _append_reason(reasons, "three_expert_recovery_mode_invalid")
        if not _is_number(risk) or not 0 < float(risk) <= 0.25:
            _append_reason(reasons, "three_expert_risk_budget_invalid")
        if prior is _MISSING:
            _append_reason(reasons, "three_expert_third_prior_missing")
        elif not _is_number(prior) or not 0 <= float(prior) <= 8:
            _append_reason(reasons, "three_expert_third_prior_invalid")


def _validate_native_results(
    native_results: Any,
    identity: Mapping[str, Any] | None,
    reasons: list[str],
) -> dict[str, Mapping[str, Any]]:
    adapted = _adapt_strategy_mapping(native_results, "native_result", reasons)
    payloads: dict[str, Mapping[str, Any]] = {}
    artifact_results: dict[str, str] = {}
    common_contract: dict[str, Any] | None = None

    for strategy in STRATEGIES:
        wrapper, payload = _unwrap_native_result(adapted.get(strategy))
        if not isinstance(payload, Mapping):
            if strategy in adapted:
                _append_reason(reasons, f"native_result_invalid:{strategy}")
            continue
        payloads[strategy] = payload
        if payload.get("schema_version") != "saver.native-run.v1":
            _append_reason(reasons, f"native_schema_invalid:{strategy}")

        evidence = _evidence_contract(
            wrapper if isinstance(wrapper, Mapping) else {}, payload
        )
        _validate_evidence(evidence, identity, strategy, reasons)

        run_contract = payload.get("run_contract")
        if not isinstance(run_contract, Mapping):
            _append_reason(reasons, f"run_contract_missing:{strategy}")
        else:
            for field in _COMMON_RUN_CONTRACT_FIELDS:
                if field not in run_contract or (
                    field
                    in {
                        "trace_path",
                        "manifest_path",
                        "manifest_point_id",
                        "model_path",
                        "served_model_name",
                    }
                    and not _is_present(run_contract.get(field))
                ):
                    _append_reason(reasons, f"run_contract_field_missing:{strategy}:{field}")
            if common_contract is None:
                common_contract = dict(run_contract)
            else:
                for field in _COMMON_RUN_CONTRACT_FIELDS:
                    if field in common_contract and field in run_contract and not _same(
                        common_contract[field], run_contract[field]
                    ):
                        _append_reason(reasons, f"run_contract_mismatch:{strategy}:{field}")
        _validate_strategy_contract(strategy, payload, run_contract, reasons)

        artifacts = payload.get("artifacts")
        artifact_result = (
            artifacts.get("result", _MISSING)
            if isinstance(artifacts, Mapping)
            else _MISSING
        )
        if not _is_present(artifact_result):
            _append_reason(reasons, f"artifact_result_missing:{strategy}")
        elif not isinstance(artifact_result, str):
            _append_reason(reasons, f"artifact_result_invalid:{strategy}")
        else:
            artifact_results[strategy] = artifact_result
        if isinstance(artifacts, Mapping) and isinstance(run_contract, Mapping):
            for artifact_field, contract_field in (
                ("trace", "trace_path"),
                ("manifest", "manifest_path"),
            ):
                observed = artifacts.get(artifact_field, _MISSING)
                expected = run_contract.get(contract_field, _MISSING)
                if not _is_present(observed):
                    _append_reason(reasons, f"artifact_{artifact_field}_missing:{strategy}")
                elif not _same(observed, expected):
                    _append_reason(reasons, f"artifact_{artifact_field}_mismatch:{strategy}")

    seen: dict[str, str] = {}
    for strategy, artifact in artifact_results.items():
        if artifact in seen:
            _append_reason(
                reasons,
                f"artifact_result_duplicate:{seen[artifact]}:{strategy}",
            )
        else:
            seen[artifact] = strategy
    return payloads


def _validate_run_qualification(
    native_results: Mapping[str, Any], reasons: list[str]
) -> None:
    for strategy in STRATEGIES:
        result = native_results.get(strategy)
        if not isinstance(result, Mapping):
            continue
        failed = _nested(result, "requests", "failed")
        if failed is _MISSING:
            _append_reason(reasons, f"requests_failed_missing:{strategy}")
        elif not _is_number(failed):
            _append_reason(reasons, f"requests_failed_invalid:{strategy}")
        elif float(failed) != 0:
            _append_reason(reasons, f"run_failed:{strategy}")

        physical = result.get("physical_prefix_reuse")
        if not isinstance(physical, Mapping):
            _append_reason(reasons, f"physical_prefix_reuse_missing:{strategy}")
        elif physical.get("valid") is not True:
            _append_reason(reasons, f"physical_prefix_reuse_invalid:{strategy}")
            for detail in _details(physical.get("invalid_reasons")):
                _append_reason(reasons, f"physical_prefix_reuse_detail:{strategy}:{detail}")

        output = result.get("output_qualification", _MISSING)
        if isinstance(output, Mapping):
            if output.get("required") is True and output.get("valid") is not True:
                _append_reason(reasons, f"output_qualification_invalid:{strategy}")
                for detail in _details(output.get("invalid_reasons")):
                    _append_reason(reasons, f"output_qualification_detail:{strategy}:{detail}")
        elif output is not _MISSING:
            _append_reason(reasons, f"output_qualification_malformed:{strategy}")

        tier = result.get("tier_pressure_qualification", _MISSING)
        if tier is not _MISSING:
            if not isinstance(tier, Mapping):
                _append_reason(reasons, f"tier_qualification_malformed:{strategy}")
            elif tier.get("valid") is not True:
                _append_reason(reasons, f"tier_qualification_invalid:{strategy}")
                for detail in _details(tier.get("invalid_reasons")):
                    _append_reason(reasons, f"tier_qualification_detail:{strategy}:{detail}")


def _metric_values(
    native_results: Mapping[str, Any],
    path: tuple[str, ...],
    reasons: list[str],
    reason_name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    valid_path: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for strategy in STRATEGIES:
        result = native_results.get(strategy)
        if valid_path is not None and _nested(result, *valid_path) is not True:
            values[strategy] = None
            continue
        value = _nested(result, *path)
        invalid = not _is_number(value)
        if not invalid and minimum is not None:
            invalid = float(value) < minimum
        if not invalid and maximum is not None:
            invalid = float(value) > maximum
        if invalid:
            values[strategy] = None
            _append_reason(reasons, f"{reason_name}:{strategy}")
        else:
            values[strategy] = value
    return values


def _validate_resources(
    native_results: Mapping[str, Any], reasons: list[str]
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, bool | None]]]:
    values = {
        section: {
            field: {strategy: None for strategy in STRATEGIES}
            for field in fields
        }
        for section, fields in _RESOURCE_FIELDS.items()
    }
    availability = {
        section: {strategy: None for strategy in STRATEGIES}
        for section in _RESOURCE_FIELDS
    }
    for strategy in STRATEGIES:
        resources = _nested(native_results.get(strategy), "resources")
        for section, fields in _RESOURCE_FIELDS.items():
            section_values = (
                resources.get(section) if isinstance(resources, Mapping) else None
            )
            if not isinstance(section_values, Mapping):
                _append_reason(reasons, f"resource_section_missing:{strategy}:{section}")
                continue
            available = section_values.get("available", _MISSING)
            availability[section][strategy] = available if isinstance(available, bool) else None
            if available is not True:
                _append_reason(reasons, f"resource_unavailable:{strategy}:{section}")
                continue
            for field in fields:
                value = section_values.get(field, _MISSING)
                if not _is_number(value) or float(value) < 0:
                    _append_reason(reasons, f"resource_value_invalid:{strategy}:{section}.{field}")
                else:
                    values[section][field][strategy] = value
    return values, availability


def _physical_diagnostics(
    native_results: Mapping[str, Any],
    expected_windows: Sequence[Any],
    reasons: list[str],
) -> dict[str, Any]:
    scalar_fields = (
        "eligible_tokens",
        "continuous_reused_tokens",
        "ordinary_reused_tokens",
    )
    scalars = {
        field: {
            strategy: (
                None
                if _nested(native_results.get(strategy), "physical_prefix_reuse", field)
                is _MISSING
                else _nested(native_results.get(strategy), "physical_prefix_reuse", field)
            )
            for strategy in STRATEGIES
        }
        for field in scalar_fields
    }
    windows: set[str] = set()
    windows.update(str(window) for window in expected_windows)
    for result in native_results.values():
        by_phase = _nested(result, "physical_prefix_reuse", "by_phase")
        if isinstance(by_phase, Mapping):
            windows.update(str(name) for name in by_phase)
    by_window: dict[str, Any] = {}
    for window in sorted(windows):
        rates: dict[str, Any] = {}
        tokens: dict[str, Any] = {}
        for strategy in STRATEGIES:
            phase = _nested(
                native_results.get(strategy),
                "physical_prefix_reuse",
                "by_phase",
                window,
            )
            if not isinstance(phase, Mapping):
                _append_reason(
                    reasons,
                    f"physical_prefix_reuse_window_missing:{strategy}:{window}",
                )
                rates[strategy] = None
                tokens[strategy] = None
                continue
            rate = phase.get("continuous_reuse_rate", _MISSING)
            token_count = phase.get("continuous_reused_tokens", _MISSING)
            if not _is_number(rate) or not 0 <= float(rate) <= 1:
                _append_reason(
                    reasons,
                    f"window_cache_hit_rate_invalid:{strategy}:{window}",
                )
                rates[strategy] = None
            else:
                rates[strategy] = rate
            if not _is_number(token_count) or float(token_count) < 0:
                _append_reason(
                    reasons,
                    f"window_reused_tokens_invalid:{strategy}:{window}",
                )
                tokens[strategy] = None
            else:
                tokens[strategy] = token_count
        by_window[window] = {
            "continuous_reuse_rate": _comparison_metric(rates),
            "continuous_reused_tokens": _comparison_metric(tokens),
        }
    return {**scalars, "by_window": by_window}


def build_scenario_scorecard(
    scenario_id: Any,
    trace_identity: Any = None,
    capacity_sweep: Mapping[str, Any] | None = None,
    anchor_id: Any = None,
    anchor_value: Any = None,
    capacity_boundaries: Mapping[str, Any] | None = None,
    native_results: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one scorecard; malformed or unbound evidence is returned invalid.

    ``trace_identity``, ``anchor_id`` and ``anchor_value`` remain accepted for
    call compatibility, but qualification is derived only from the real
    capacity-sweep contract and bound native/manifest evidence.
    """
    del trace_identity, anchor_id, anchor_value
    reasons: list[str] = []
    if not _valid_scenario_id(scenario_id):
        _append_reason(reasons, "scenario_id_missing")
    identity = _capacity_identity(capacity_sweep, scenario_id, reasons)
    boundary_values = _extract_boundaries(capacity_boundaries, identity, reasons)
    payloads = _validate_native_results(native_results, identity, reasons)
    _validate_run_qualification(payloads, reasons)

    hit_rates = _metric_values(
        payloads,
        ("physical_prefix_reuse", "continuous_reuse_rate"),
        reasons,
        "cache_hit_rate_invalid",
        minimum=0,
        maximum=1,
        valid_path=("physical_prefix_reuse", "valid"),
    )
    throughputs = _metric_values(
        payloads,
        ("requests", "total_token_throughput"),
        reasons,
        "throughput_invalid",
        minimum=0,
    )
    latencies = _metric_values(
        payloads,
        ("external_kv_access_latency_us", "physical_key_token_weighted_mean"),
        reasons,
        "kv_access_latency_value_invalid",
        minimum=0,
        valid_path=("external_kv_access_latency_us", "valid"),
    )
    for strategy in STRATEGIES:
        latency = _nested(payloads.get(strategy), "external_kv_access_latency_us")
        if not isinstance(latency, Mapping):
            _append_reason(reasons, f"kv_access_latency_missing:{strategy}")
        else:
            if latency.get("available") is not True:
                _append_reason(reasons, f"kv_access_latency_unavailable:{strategy}")
                latencies[strategy] = None
            if latency.get("valid") is not True:
                _append_reason(reasons, f"kv_access_latency_invalid:{strategy}")
                for detail in _details(latency.get("invalid_reasons")):
                    _append_reason(reasons, f"kv_access_latency_detail:{strategy}:{detail}")

    resource_values, availability = _validate_resources(payloads, reasons)
    request_throughput = _metric_values(
        payloads,
        ("requests", "request_throughput"),
        reasons,
        "request_throughput_invalid",
        minimum=0,
    )
    resources = {
        section: {
            "available": availability[section],
            **{
                field: _comparison_metric(resource_values[section][field])
                for field in fields
            },
        }
        for section, fields in _RESOURCE_FIELDS.items()
    }
    expected_windows = (
        identity.get("score_windows", ()) if identity is not None else ()
    )
    physical_diagnostics = _physical_diagnostics(
        payloads, expected_windows, reasons
    )
    valid = not reasons
    return {
        "schema_version": "saver.scenario-scorecard.v1",
        "scenario_id": scenario_id,
        "capacity_sweep": dict(capacity_sweep) if isinstance(capacity_sweep, Mapping) else None,
        "anchor": identity.get("anchor") if identity is not None else None,
        "qualification": {
            "valid": valid,
            "qualified": valid,
            "reasons": reasons,
            "invalid_reasons": reasons,
        },
        "effective_context": _effective_context(boundary_values),
        "cache_hit_rate": _comparison_metric(hit_rates),
        "throughput": _comparison_metric(throughputs),
        "mean_kv_access_latency_us": _comparison_metric(latencies),
        "resources": resources,
        "diagnostics": {
            "request_throughput": request_throughput,
            "physical_prefix_reuse": physical_diagnostics,
        },
    }


def _is_scorecard(value: Any) -> bool:
    return (
        isinstance(value, Mapping)
        and value.get("schema_version") == "saver.scenario-scorecard.v1"
        and "scenario_id" in value
        and "effective_context" in value
    )


def _suite_item(item: Any) -> tuple[Any, Mapping[str, Any] | None, dict[str, Any] | None]:
    if _is_scorecard(item):
        return item.get("scenario_id"), None, dict(item)
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], Mapping):
        scenario_id, spec = item
        return scenario_id, {**dict(spec), "scenario_id": scenario_id}, None
    if isinstance(item, Mapping):
        return item.get("scenario_id"), item, None
    return None, None, None


def _malformed_scorecard(scenario_id: Any, reason: str) -> dict[str, Any]:
    scorecard = build_scenario_scorecard(scenario_id=scenario_id)
    scorecard["qualification"] = {
        "valid": False,
        "qualified": False,
        "reasons": [reason],
        "invalid_reasons": [reason],
    }
    return scorecard


def build_scenario_suite_scorecard(
    sequence: Sequence[Any] | Mapping[Any, Any],
) -> dict[str, Any]:
    """Build an indexed suite with qualification and no cross-scenario average."""
    suite_reasons: list[str] = []
    if isinstance(sequence, Mapping):
        items: list[Any] = []
        for scenario_id, spec in sequence.items():
            if _is_scorecard(spec):
                items.append(spec)
            elif isinstance(spec, Mapping):
                items.append({**dict(spec), "scenario_id": scenario_id})
            else:
                items.append((scenario_id, {}))
    elif isinstance(sequence, Sequence) and not isinstance(sequence, (str, bytes)):
        items = list(sequence)
    else:
        items = []
        _append_reason(suite_reasons, "scenario_suite_invalid")

    scenarios: dict[Any, dict[str, Any]] = {}
    for index, item in enumerate(items):
        scenario_id, spec, scorecard = _suite_item(item)
        if not _valid_scenario_id(scenario_id):
            _append_reason(suite_reasons, f"scenario_id_missing:{index}")
            continue
        if scenario_id in scenarios:
            _append_reason(suite_reasons, f"duplicate_scenario:{scenario_id}")
            continue
        if scorecard is not None:
            built = scorecard
        elif spec is not None:
            allowed = {
                key: spec.get(key)
                for key in (
                    "scenario_id",
                    "trace_identity",
                    "capacity_sweep",
                    "anchor_id",
                    "anchor_value",
                    "capacity_boundaries",
                    "native_results",
                )
            }
            built = build_scenario_scorecard(**allowed)
        else:
            built = _malformed_scorecard(scenario_id, "scenario_spec_malformed")
        scenarios[scenario_id] = built
        qualification = built.get("qualification")
        if not isinstance(qualification, Mapping) or qualification.get("valid") is not True:
            _append_reason(suite_reasons, f"scenario_unqualified:{scenario_id}")

    qualified = not suite_reasons
    return {
        "schema_version": "saver.scenario-scorecard-suite.v1",
        "qualification": {
            "valid": qualified,
            "qualified": qualified,
            "reasons": suite_reasons,
            "invalid_reasons": suite_reasons,
        },
        "scenarios": scenarios,
    }


__all__ = [
    "STRATEGIES",
    "build_scenario_scorecard",
    "build_scenario_suite_scorecard",
]
