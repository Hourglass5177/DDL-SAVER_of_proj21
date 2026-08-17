"""Build the final per-scenario summary from native result artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SYSTEMS = ("saver", "lmcache", "vllm_apc", "native")
MAIN_SCENARIOS = (
    "longdoc",
    "multi-doc-rag",
    "multi-turn-rag",
    "long-chat",
    "tool-agent",
    "coding-repository-agent",
    "shared-prefix-fanout",
    "mixed-production",
)
GUARDRAILS = (
    "guardrail-symmetric",
    "guardrail-seeded-no-reuse",
)
SCENARIOS = (*MAIN_SCENARIOS, *GUARDRAILS)
LABELS = {
    "longdoc": ("LongDoc repeated QA and summary", "LongDoc"),
    "multi-doc-rag": ("Multi-document RAG", "Multi-doc RAG"),
    "multi-turn-rag": ("Multi-turn RAG", "Multi-turn RAG"),
    "long-chat": ("Long conversation recovery", "Long chat"),
    "tool-agent": ("Agent tool calling", "Tool Agent"),
    "coding-repository-agent": ("Agentic coding and repository", "Coding Agent"),
    "shared-prefix-fanout": ("Shared-prefix fan-out", "Shared prefix"),
    "mixed-production": ("Mixed multi-tenant production", "Mixed"),
    "guardrail-symmetric": ("Symmetric LRU-friendly guardrail", "Symmetric"),
    "guardrail-seeded-no-reuse": ("Seeded no-reuse guardrail", "No reuse"),
}


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-summary", type=Path)
    return parser.parse_args()


def _nested(value: Any, *path: str) -> Any:
    for field in path:
        if not isinstance(value, dict):
            return None
        value = value.get(field)
    return value


def _metric(result: dict[str, Any], arm: str) -> dict[str, Any]:
    resources = result.get("resources", {})
    windows: list[dict[str, Any]] = []
    working_sets = _nested(
        result,
        "workload_contract",
        "working_set",
        "progressive_reusable_blocks_by_window",
    ) or {}
    for window_id, window in result.get("scored_windows", {}).items():
        windows.append(
            {
                "window_id": window_id,
                "working_set_blocks": working_sets.get(window_id),
                "cache_hit_rate": _nested(
                    window, "physical_prefix_reuse", "continuous_reuse_rate"
                ),
                "throughput_tokens_per_second": _nested(
                    window, "requests", "total_token_throughput"
                ),
                "mean_ttft_ms": _nested(window, "requests", "mean_ttft_ms"),
            }
        )
    external = (
        _nested(result, "backend_metrics", "mean_retrieve_latency_us")
        if arm == "lmcache"
        else _nested(
            result,
            "scored_external_kv_access_latency_us",
            "mean",
        )
    )
    scenario = _nested(result, "workload_contract", "catalog_id")
    status = (
        "overhead-only"
        if scenario == "guardrail-seeded-no-reuse"
        else "qualified"
    )
    return {
        "status": status,
        "successful_requests": _nested(result, "request_performance", "successful_request_count"),
        "scored_requests": _nested(result, "scored_requests", "successful"),
        "cache_hit_rate": _nested(
            result, "scored_physical_prefix_reuse", "continuous_reuse_rate"
        ),
        "throughput_tokens_per_second": _nested(result, "throughput", "headline"),
        "mean_ttft_ms": (
            1000 * float(_nested(result, "request_performance", "ttft_s", "mean"))
            if _nested(result, "request_performance", "ttft_s", "mean") is not None
            else None
        ),
        "external_access_latency_us": external,
        "cpu_cores_mean": _nested(resources, "process_tree", "cpu_cores_mean"),
        "rss_peak_bytes": _nested(resources, "process_tree", "rss_peak_bytes"),
        "gpu_memory_peak_bytes": _nested(
            resources, "gpu_process_memory", "memory_peak_bytes"
        ),
        "ssd_allocated_peak_bytes": _nested(
            resources, "storage_footprint", "allocated_peak_bytes"
        ),
        "gpu_capacity_blocks": (
            (_nested(result, "workload_contract", "tier_profile", "tier_blocks") or [None])[0]
        ),
        "windows": windows,
    }


def _service_qualified_capacity(
    systems: dict[str, dict[str, Any]],
) -> tuple[str | None, dict[str, int | None]]:
    reference = "vllm_apc" if "vllm_apc" in systems else (
        "lmcache" if "lmcache" in systems else None
    )
    boundaries = {system: None for system in SYSTEMS}
    if reference is None:
        return None, boundaries
    baseline_windows = {
        item["window_id"]: item for item in systems[reference].get("windows", [])
    }
    for system, metrics in systems.items():
        boundary = None
        for window in metrics.get("windows", []):
            baseline = baseline_windows.get(window["window_id"])
            hit = window.get("cache_hit_rate")
            throughput = window.get("throughput_tokens_per_second")
            ttft = window.get("mean_ttft_ms")
            if (
                baseline is None
                or hit is None
                or hit < 0.80
                or throughput is None
                or throughput < 0.85 * baseline["throughput_tokens_per_second"]
                or ttft is None
                or ttft > 1.50 * baseline["mean_ttft_ms"]
            ):
                break
            boundary = int(window["working_set_blocks"])
        boundaries[system] = boundary
    return reference, boundaries


def _equivalent_reusable_working_set(metrics: dict[str, Any]) -> float | None:
    values = [
        float(window["working_set_blocks"]) * float(window["cache_hit_rate"])
        for window in metrics.get("windows", [])
        if window.get("working_set_blocks") is not None
        and window.get("cache_hit_rate") is not None
    ]
    return max(values, default=None)


def main() -> int:
    args = _args()
    summary: dict[str, Any] = {
        "schema_version": "ddl-saver.final-business-matrix.v2",
        "scenario_order": list(MAIN_SCENARIOS),
        "guardrail_order": list(GUARDRAILS),
        "system_order": list(SYSTEMS),
        "cross_scenario_averaging": False,
        "single_request_max_effective_context_factor": 287 / 159,
        "scenarios": {
            scenario: {
                "label": LABELS[scenario][0],
                "short_label": LABELS[scenario][1],
                "systems": {},
            }
            for scenario in SCENARIOS
        },
    }
    if args.base_summary:
        previous = json.loads(args.base_summary.read_text(encoding="utf-8"))
        for scenario in SCENARIOS:
            summary["scenarios"][scenario]["systems"].update(
                previous.get("scenarios", {})
                .get(scenario, {})
                .get("systems", {})
            )
    for root in args.root:
        for path in root.rglob("result.json"):
            result = json.loads(path.read_text(encoding="utf-8"))
            arm = result.get("arm_id")
            scenario = _nested(result, "workload_contract", "catalog_id")
            if arm not in SYSTEMS or scenario not in SCENARIOS:
                continue
            summary["scenarios"][scenario]["systems"][arm] = _metric(result, arm)
    for scenario in SCENARIOS:
        systems = summary["scenarios"][scenario]["systems"]
        reference, qualified_boundaries = _service_qualified_capacity(systems)
        equivalent = {
            system: (
                None
                if system == "native"
                else _equivalent_reusable_working_set(metrics)
            )
            for system, metrics in systems.items()
        }
        denominator = equivalent.get("vllm_apc")
        qualified_denominator = qualified_boundaries.get(reference) if reference else None
        if reference == "vllm_apc" and qualified_denominator is None:
            qualified_denominator = systems[reference].get("gpu_capacity_blocks")
        scenario_summary = summary["scenarios"][scenario]
        scenario_summary["effective_context_reference"] = "vllm_apc"
        scenario_summary["effective_context_reference_blocks"] = denominator
        scenario_summary["service_qualified_reference_blocks"] = qualified_denominator
        for system, metrics in systems.items():
            metrics.pop("effective_context_boundary_blocks", None)
            reusable_blocks = equivalent[system]
            metrics["effective_reusable_working_set_blocks"] = reusable_blocks
            metrics["effective_context_factor"] = (
                reusable_blocks / denominator
                if reusable_blocks is not None and denominator
                else None
            )
            qualified_boundary = qualified_boundaries[system]
            metrics["service_qualified_boundary_blocks"] = qualified_boundary
            metrics["service_qualified_context_factor"] = (
                qualified_boundary / qualified_denominator
                if qualified_boundary is not None and qualified_denominator
                else None
            )
        for system in SYSTEMS:
            systems.setdefault(system, {"status": "N/A"})
    summary["qualified_result_count"] = sum(
        metrics.get("status") == "qualified"
        for scenario in summary["scenarios"].values()
        for metrics in scenario["systems"].values()
    )
    summary["observed_result_count"] = sum(
        metrics.get("status") in {"qualified", "overhead-only"}
        for scenario in summary["scenarios"].values()
        for metrics in scenario["systems"].values()
    )
    summary["expected_result_count"] = len(SCENARIOS) * len(SYSTEMS)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
