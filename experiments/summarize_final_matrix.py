"""Build the final per-scenario summary from native result artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SYSTEMS = ("saver", "lmcache", "native", "vllm_apc")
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


def _capacity(systems: dict[str, dict[str, Any]]) -> tuple[str | None, dict[str, int | None]]:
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


def main() -> int:
    args = _args()
    summary: dict[str, Any] = {
        "schema_version": "ddl-saver.final-business-matrix.v1",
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
        reference, boundaries = _capacity(systems)
        denominator = boundaries.get(reference) if reference else None
        reference_kind = "measured_progressive_boundary"
        if reference == "vllm_apc" and denominator is None:
            denominator = systems[reference].get("gpu_capacity_blocks")
            reference_kind = "gpu_physical_capacity_anchor"
        summary["scenarios"][scenario]["capacity_reference_blocks"] = denominator
        summary["scenarios"][scenario]["capacity_reference_kind"] = reference_kind
        summary["scenarios"][scenario]["capacity_reference"] = reference
        for system, metrics in systems.items():
            boundary = boundaries[system]
            effective_boundary = (
                denominator if system == reference and boundary is None else boundary
            )
            metrics["effective_context_boundary_blocks"] = effective_boundary
            metrics["effective_context_factor"] = (
                effective_boundary / denominator
                if effective_boundary is not None and denominator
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
