"""Render the final per-scenario business-matrix figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SYSTEMS = ("saver", "lmcache", "vllm_apc", "native")
LABELS = {
    "saver": "DDL-SAVER",
    "lmcache": "LMCache",
    "vllm_apc": "vLLM APC",
    "native": "Native",
}
COLORS = {
    "saver": "#d1495b",
    "lmcache": "#2a9d8f",
    "vllm_apc": "#264653",
    "native": "#a6a6a6",
}


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 180,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "font.size": 9,
        }
    )


def _value(data: dict, scenario: str, system: str, metric: str) -> float:
    value = data["scenarios"][scenario]["systems"].get(system, {}).get(metric)
    return np.nan if value is None else float(value)


def _active_systems(data: dict, scenarios: list[str], metric: str) -> list[str]:
    return [
        system
        for system in SYSTEMS
        if any(not np.isnan(_value(data, scenario, system, metric)) for scenario in scenarios)
    ]


def _grouped_bars(
    data: dict,
    scenarios: list[str],
    metric: str,
    ylabel: str,
    title: str,
    output: Path,
    scale: float = 1.0,
) -> None:
    x = np.arange(len(scenarios))
    systems = _active_systems(data, scenarios, metric)
    width = 0.78 / max(1, len(systems))
    fig, ax = plt.subplots(figsize=(13.2, 4.8))
    center = (len(systems) - 1) / 2
    for index, system in enumerate(systems):
        values = [_value(data, scenario, system, metric) * scale for scenario in scenarios]
        ax.bar(
            x + (index - center) * width,
            values,
            width,
            label=LABELS[system],
            color=COLORS[system],
        )
    ax.set_xticks(
        x,
        [data["scenarios"][item]["short_label"] for item in scenarios],
        rotation=20,
        ha="right",
    )
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(ncol=len(systems), frameon=False)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def _resources(data: dict, scenarios: list[str], output: Path) -> None:
    fields = (
        ("cpu_cores_mean", "Mean CPU cores", 1.0),
        ("rss_peak_bytes", "Peak RSS (GiB)", 1 / 2**30),
        ("gpu_memory_peak_bytes", "Peak GPU memory (GiB)", 1 / 2**30),
        ("ssd_allocated_peak_bytes", "Peak SSD footprint (MiB)", 1 / 2**20),
    )
    x = np.arange(len(scenarios))
    width = 0.19
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.2))
    for ax, (metric, title, scale) in zip(axes.flat, fields, strict=True):
        systems = _active_systems(data, scenarios, metric)
        local_width = 0.78 / max(1, len(systems))
        center = (len(systems) - 1) / 2
        for index, system in enumerate(systems):
            values = [_value(data, scenario, system, metric) * scale for scenario in scenarios]
            ax.bar(
                x + (index - center) * local_width,
                values,
                local_width,
                color=COLORS[system],
                label=LABELS[system],
            )
        ax.set_xticks(x, [data["scenarios"][item]["short_label"] for item in scenarios], rotation=22, ha="right")
        ax.set_title(title)
    axes[0, 0].legend(ncol=4, frameon=False, fontsize=8)
    fig.suptitle("Per-scenario resource usage (no cross-scenario averaging)", y=1.01)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def _progressive(data: dict, scenarios: list[str], output: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.2), sharey=True)
    for ax, scenario in zip(axes.flat, scenarios, strict=True):
        systems = data["scenarios"][scenario]["systems"]
        for system in SYSTEMS:
            windows = systems.get(system, {}).get("windows") or []
            if not windows:
                continue
            ax.plot(
                [item["working_set_blocks"] for item in windows],
                [100 * item["cache_hit_rate"] for item in windows],
                marker="o",
                linewidth=1.7,
                markersize=3.5,
                color=COLORS[system],
                label=LABELS[system],
            )
        ax.set_title(data["scenarios"][scenario]["short_label"])
        ax.set_xlabel("Reusable WSS (blocks)")
        ax.set_ylim(0, 103)
    axes[0, 0].set_ylabel("Continuous physical reuse (%)")
    axes[1, 0].set_ylabel("Continuous physical reuse (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("Progressive pressure curves", y=0.995)
    fig.legend(
        handles,
        labels,
        ncol=len(labels),
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.955),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def _gain_heatmap(data: dict, scenarios: list[str], output: Path) -> None:
    metrics = (
        ("cache_hit_rate", "Hit rate", True),
        ("throughput_tokens_per_second", "Throughput", True),
        ("mean_ttft_ms", "Mean TTFT", False),
    )
    baselines = ("lmcache", "vllm_apc")
    columns = [f"{name} vs {LABELS[base]}" for _, name, _ in metrics for base in baselines]
    matrix = np.full((len(scenarios), len(columns)), np.nan)
    for row, scenario in enumerate(scenarios):
        for metric_index, (metric, _, higher) in enumerate(metrics):
            saver = _value(data, scenario, "saver", metric)
            for base_index, baseline in enumerate(baselines):
                base = _value(data, scenario, baseline, metric)
                if np.isnan(saver) or np.isnan(base) or base == 0:
                    continue
                gain = saver / base - 1
                matrix[row, metric_index * 2 + base_index] = gain if higher else -gain
    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    image = ax.imshow(matrix * 100, cmap="RdYlGn", vmin=-50, vmax=50, aspect="auto")
    ax.set_xticks(np.arange(len(columns)), columns, rotation=25, ha="right")
    ax.set_yticks(np.arange(len(scenarios)), [data["scenarios"][item]["label"] for item in scenarios])
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            ax.text(col, row, "N/A" if np.isnan(value) else f"{value * 100:+.1f}%", ha="center", va="center", fontsize=8)
    ax.set_title("DDL-SAVER relative gain by scenario (green is better)")
    fig.colorbar(image, ax=ax, label="Relative gain (%)")
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def _preemption_strategy(output: Path) -> None:
    scenarios = ("Session branch", "RAG", "Agent", "Total")
    native = np.array((3241, 2176, 2394, 7811))
    previous = np.array((2373, 1865, 4460, 8698))
    set_planning = np.array((2430, 1866, 2149, 6445))
    x = np.arange(len(scenarios))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10.8, 4.8))
    ax.bar(x - width, native, width, label="Native", color="#edae49")
    ax.bar(x, previous, width, label="Previous policy", color="#8a94a6")
    bars = ax.bar(x + width, set_planning, width, label="Set planning", color="#008b95")
    for bar, value in zip(bars, set_planning, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 90, f"{value}", ha="center", fontsize=8)
    ax.set_xticks(x, scenarios)
    ax.set_ylabel("Recomputed tokens (lower is better)")
    ax.set_title("Preemption-aware set planning")
    ax.legend(frameon=False, ncol=3)
    ax.text(
        0.99,
        0.95,
        "Total recompute: -17.5% vs Native\nPreemptions: 7 → 5 (same as Native)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        color="#172033",
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def _guardrails(data: dict, scenarios: list[str], output: Path) -> None:
    fields = (
        ("cache_hit_rate", "Continuous physical reuse (%)", 100.0),
        ("throughput_tokens_per_second", "Total-token throughput (tok/s)", 1.0),
        ("mean_ttft_ms", "Mean TTFT (ms)", 1.0),
        ("rss_peak_bytes", "Peak RSS (GiB)", 1 / 2**30),
    )
    x = np.arange(len(scenarios))
    width = 0.19
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2))
    for ax, (metric, title, scale) in zip(axes.flat, fields, strict=True):
        systems = _active_systems(data, scenarios, metric)
        local_width = 0.78 / max(1, len(systems))
        center = (len(systems) - 1) / 2
        for index, system in enumerate(systems):
            values = [
                _value(data, scenario, system, metric) * scale
                for scenario in scenarios
            ]
            ax.bar(
                x + (index - center) * local_width,
                values,
                local_width,
                color=COLORS[system],
                label=LABELS[system],
            )
        ax.set_xticks(
            x,
            [data["scenarios"][item]["short_label"] for item in scenarios],
        )
        ax.set_title(title)
    axes[0, 0].legend(ncol=4, frameon=False, fontsize=8)
    fig.suptitle("LRU-friendly and no-reuse guardrails", y=1.01)
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    args = _args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    scenarios = list(data["scenario_order"])
    guardrails = list(data.get("guardrail_order", ()))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _style()
    _grouped_bars(data, scenarios, "cache_hit_rate", "Continuous physical reuse (%)", "Cache hit rate by business scenario", args.output_dir / "cache-hit-rate.png", 100)
    _grouped_bars(data, scenarios, "throughput_tokens_per_second", "Tokens/s", "Total-token throughput by business scenario", args.output_dir / "throughput.png")
    _grouped_bars(data, scenarios, "mean_ttft_ms", "Milliseconds", "Mean TTFT by business scenario", args.output_dir / "mean-ttft.png")
    _grouped_bars(data, scenarios, "effective_context_factor", "Factor", "Cross-request effective context vs GPU-only vLLM APC", args.output_dir / "effective-context-factor.png")
    _resources(data, scenarios, args.output_dir / "resource-usage.png")
    _progressive(data, scenarios, args.output_dir / "progressive-pressure.png")
    _gain_heatmap(data, scenarios, args.output_dir / "saver-relative-gain.png")
    _preemption_strategy(args.output_dir / "preemption-strategy.png")
    if guardrails:
        _guardrails(data, guardrails, args.output_dir / "guardrail-overhead.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
