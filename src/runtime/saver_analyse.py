"""Analyse SAVER benchmark matrix results.

Produces a structured report comparing SAVERConnector (CPU+SSD three-tier)
against LMCache CPU offload and vLLM APC baselines across the four competition
evaluation dimensions.
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any


def geometric_mean(values: list[float]) -> float:
    """Compute geometric mean (process-group aggregation)."""
    if not values:
        return 0.0
    vals = [v for v in values if v > 0]
    if not vals:
        return 0.0
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def load_results(path: str = "tmp/saver_bench/matrix_results.json") -> list[dict]:
    data = json.loads(Path(path).read_text())
    return [r for r in data if "skipped" not in r and r.get("phase", {}).get("num_success", 0) > 0]


def _mode_label(mode: str) -> str:
    return {"saver": "SAVER v1 (CPU+SSD)", "saver-v2": "SAVER v2 (CPU+SSD)", "lmcache-cpu": "LMCache CPU", "apc": "vLLM APC"}.get(mode, mode)


def analyse(results: list[dict]) -> dict[str, Any]:
    """Compute per-mode aggregated metrics across all configs."""
    by_mode = defaultdict(list)
    by_pressure: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))

    for r in results:
        cfg = r["config"]
        mode = cfg["connector_mode"]
        m = r["metrics"]
        v = r.get("validation", {})

        if m.get("ttft_ratio", 1.0) <= 0:
            continue  # invalid data

        sys_info = r.get("system", {})
        saver_info = r.get("saver", {})
        entry = {
            "context_len": cfg["context_len"],
            "gpu_util": cfg["gpu_util"],
            "output_len": cfg["output_len"],
            # Performance
            "ttft_ratio": m["ttft_ratio"],
            "ttft_cold_ms": m["avg_ttft_cold_ms"],
            "ttft_warm_ms": m["avg_ttft_warm_ms"],
            "e2e_cold_ms": m.get("avg_e2e_cold_ms", 0),
            "e2e_warm_ms": m.get("avg_e2e_warm_ms", 0),
            "cache_hit_warm": m["cache_hit_rate_warm"],
            "cache_hit": m["cache_hit_rate"],
            "context_extension": m.get("context_extension_factor"),
            "throughput_tok_s": m["throughput_tok_s"],
            "throughput_ratio": m.get("throughput_ratio", 1.0),
            # System overhead
            "cpu_rss_peak_mb": sys_info.get("cpu_rss_peak_mb", 0),
            "cpu_pct_mean": sys_info.get("cpu_pct_mean", 0),
            "gpu_mem_delta_mb": sys_info.get("gpu_mem_delta_mb", 0),
            "server_startup_s": sys_info.get("server_startup_s", 0),
            "pt_files": sys_info.get("pt_files_added", 0),
            "payload_mb": sys_info.get("payload_mb_added", 0),
            # SAVER internals
            "ghost_hits": saver_info.get("ghost_hits", 0),
            "ftrl_updates": saver_info.get("ftrl_updates", 0),
            "eviction_count": saver_info.get("eviction_count", 0),
            "demote_count": saver_info.get("demote_count", 0),
            "admission_rejects": saver_info.get("admission_rejects", 0),
            "load_latency_us": saver_info.get("load_avg_latency_us", 0),
            # Validation
            "exact_match": v.get("exact_match"),
        }
        by_mode[mode].append(entry)

        # Group by pressure (context × gpu_util)
        pressure = f"ctx={cfg['context_len']} gpu={cfg['gpu_util']}"
        for olen_key in [16, 128]:
            if cfg["output_len"] == olen_key:
                by_pressure[pressure][mode].append(entry)

    report: dict[str, Any] = {
        "total_configs": len(results),
        "per_mode": {},
        "best_pressure": {},
        "competition_metrics": {},
        "geometric_means": {},
    }

    # Per-mode aggregates — all competition dimensions
    for mode, entries in by_mode.items():
        if not entries:
            continue
        ttft_ratios = [e["ttft_ratio"] for e in entries]
        cache_hits = [e["cache_hit_warm"] for e in entries]
        extensions = [
            e["context_extension"] for e in entries
            if e["context_extension"] is not None
        ]
        throughputs = [e["throughput_tok_s"] for e in entries]
        cpu_rss = [e["cpu_rss_peak_mb"] for e in entries if e["cpu_rss_peak_mb"] > 0]
        gpu_delta = [e["gpu_mem_delta_mb"] for e in entries if e["gpu_mem_delta_mb"] > 0]
        ghosts = [e["ghost_hits"] for e in entries]
        ftrls = [e["ftrl_updates"] for e in entries]
        evictions = [e["eviction_count"] for e in entries]
        matches = [e["exact_match"] for e in entries if e["exact_match"] is not None]

        report["per_mode"][mode] = {
            "label": _mode_label(mode),
            "num_configs": len(entries),
            # Performance
            "ttft_ratio_mean": round(mean(ttft_ratios), 4),
            "ttft_ratio_median": round(median(ttft_ratios), 4),
            "ttft_ratio_best": round(min(ttft_ratios), 4),
            "ttft_ratio_geomean": round(geometric_mean(ttft_ratios), 4),
            "cache_hit_warm_mean": round(mean(cache_hits), 4),
            "context_extension_mean": (
                round(mean(extensions), 2) if extensions else None
            ),
            "throughput_mean": round(mean(throughputs), 1),
            # System overhead
            "cpu_rss_peak_mean": round(mean(cpu_rss), 1) if cpu_rss else 0,
            "gpu_delta_mean": round(mean(gpu_delta), 1) if gpu_delta else 0,
            # SAVER internals
            "ghost_hits_total": sum(ghosts),
            "ftrl_updates_total": sum(ftrls),
            "evictions_total": sum(evictions),
            # Validation
            "exact_match_rate": round(sum(1 for m in matches if m) / max(len(matches), 1), 2) if matches else 0,
        }

    # Geometric mean TTFT ratios (process-group headline)
    for mode, entries in by_mode.items():
        if entries:
            report["geometric_means"][mode] = round(
                geometric_mean([e["ttft_ratio"] for e in entries]), 4
            )

    # Best pressure level for SAVER (where ttft_ratio is lowest)
    saver_by_pressure = {}
    for pressure, modes in by_pressure.items():
        if "saver" in modes and modes["saver"]:
            ratios = [e["ttft_ratio"] for e in modes["saver"]]
            saver_by_pressure[pressure] = {
                "ttft_ratio_mean": round(mean(ratios), 4),
                "ttft_ratio_best": round(min(ratios), 4),
                "num_configs": len(modes["saver"]),
            }
    report["best_pressure"] = (
        sorted(saver_by_pressure.items(), key=lambda x: x[1]["ttft_ratio_mean"])
    )

    _all_modes = ["saver-v2", "lmcache-cpu", "apc", "native"]
    # Competition five-dimension summary
    report["competition_metrics"] = {
        "performance": {
            "kv_cache_hit_rate": {
                mode: report["per_mode"].get(mode, {}).get("cache_hit_warm_mean", 0)
                for mode in _all_modes if mode in report["per_mode"]
            },
            "ttft_ratio": {
                mode: report["per_mode"].get(mode, {}).get("ttft_ratio_geomean", 1)
                for mode in _all_modes if mode in report["per_mode"]
            },
            "context_extension": {
                mode: report["per_mode"].get(mode, {}).get("context_extension_mean", 0)
                for mode in _all_modes if mode in report["per_mode"]
            },
            "throughput": {
                mode: report["per_mode"].get(mode, {}).get("throughput_mean", 0)
                for mode in _all_modes if mode in report["per_mode"]
            },
        },
        "system_overhead": {
            "cpu_rss_peak_mb": {
                mode: report["per_mode"].get(mode, {}).get("cpu_rss_peak_mean", 0)
                for mode in _all_modes if mode in report["per_mode"]
            },
            "gpu_mem_delta_mb": {
                mode: report["per_mode"].get(mode, {}).get("gpu_delta_mean", 0)
                for mode in _all_modes if mode in report["per_mode"]
            },
        },
        "innovation": {
            "ghost_hits": {
                mode: report["per_mode"].get(mode, {}).get("ghost_hits_total", 0)
                for mode in ["saver-v2"] if mode in report["per_mode"]
            },
            "ftrl_updates": {
                mode: report["per_mode"].get(mode, {}).get("ftrl_updates_total", 0)
                for mode in ["saver-v2"] if mode in report["per_mode"]
            },
            "evictions": {
                mode: report["per_mode"].get(mode, {}).get("evictions_total", 0)
                for mode in ["saver-v2"] if mode in report["per_mode"]
            },
        },
        "correctness": {
            mode: report["per_mode"].get(mode, {}).get("exact_match_rate", 0)
            for mode in _all_modes if mode in report["per_mode"]
        },
    }

    return report


def print_report(report: dict) -> None:
    """Print a human-readable report to stdout."""
    print("\n" + "=" * 70)
    print("  SAVERConnector Benchmark — Matrix Analysis Report")
    print("=" * 70)

    print(f"\n  Total valid configs: {report['total_configs']}")

    # ── Performance table ──
    headers = ["Mode", "N", "TTFT geomean", "Cache hit", "Ext", "Tput", "Match"]
    print(f"\n  {'Performance':—^68}")
    print(f"  {headers[0]:<20} {headers[1]:>4} {headers[2]:>13} {headers[3]:>10} {headers[4]:>6} {headers[5]:>8} {headers[6]:>6}")
    print("  " + "-" * 68)
    for mode in ["saver-v2", "lmcache-cpu", "apc", "native"]:
        m = report["per_mode"].get(mode, {})
        if not m:
            continue
        extension = m["context_extension_mean"]
        extension_text = f"{extension:>6.1f}" if extension is not None else "   N/A"
        print(f"  {m['label']:<20} {m['num_configs']:>4} {m['ttft_ratio_geomean']:>13.4f} {m['cache_hit_warm_mean']:>10.1%} {extension_text} {m['throughput_mean']:>8.0f} {m['exact_match_rate']:>6.0%}")

    # ── System overhead table ──
    print(f"\n  {'System Overhead':—^68}")
    print(f"  {'Mode':<20} {'CPU RSS(MB)':>12} {'GPU Δ(MB)':>10}")
    print("  " + "-" * 42)
    for mode in ["saver-v2", "lmcache-cpu", "apc", "native"]:
        m = report["per_mode"].get(mode, {})
        if not m:
            continue
        print(f"  {m['label']:<20} {m['cpu_rss_peak_mean']:>12.1f} {m['gpu_delta_mean']:>10.1f}")

    # ── SAVER internals table ──
    if report["per_mode"].get("saver-v2"):
        m = report["per_mode"]["saver-v2"]
        print(f"\n  {'SAVER Internals (Innovation Evidence)':—^68}")
        print(f"  Ghost hits: {m['ghost_hits_total']}  |  FTRL updates: {m['ftrl_updates_total']}  |  Evictions: {m['evictions_total']}")

    # Best pressure
    print(f"\n  Best pressure levels for SAVER (lowest TTFT ratio):")
    for pressure, data in report["best_pressure"][:5]:
        print(f"    {pressure:<25} ttft_ratio={data['ttft_ratio_mean']:.3f} "
              f"(best={data['ttft_ratio_best']:.3f}) n={data['num_configs']}")

    # Geometric mean headline
    if report["geometric_means"]:
        print(f"\n  Geometric Mean TTFT Ratios (process-group):")
        for mode, gm in report["geometric_means"].items():
            print(f"    {_mode_label(mode):<22} geomean={gm:.4f}")
        saver_gm = report["geometric_means"].get("saver-v2", 0)
        lmcache_gm = report["geometric_means"].get("lmcache-cpu", 0)
        apc_gm = report["geometric_means"].get("apc", 0)
        native_gm = report["geometric_means"].get("native", 0)
        if saver_gm > 0:
            if native_gm > 0:
                print(f"    SAVER vs Native:   {((1 - saver_gm/native_gm)*100):+.1f}%")
            if lmcache_gm > 0:
                print(f"    SAVER vs LMCache:  {((1 - saver_gm/lmcache_gm)*100):+.1f}%")
            if apc_gm > 0:
                print(f"    SAVER vs APC:      {((1 - saver_gm/apc_gm)*100):+.1f}%")
    # Competition five-dimension summary
    cm = report.get("competition_metrics", {})
    perf = cm.get("performance", {})
    overhead = cm.get("system_overhead", {})
    innov = cm.get("innovation", {})
    corr = cm.get("correctness", {})

    if perf:
        print(f"\n  Competition — Performance (30%):")
        for metric, modes in perf.items():
            vals = ", ".join(f"{mode}={val:.3f}" for mode, val in modes.items())
            print(f"    {metric}: {vals}")

    if overhead:
        print(f"\n  Competition — System Overhead (20%):")
        for metric, modes in overhead.items():
            vals = ", ".join(f"{mode}={val:.1f}MB" for mode, val in modes.items())
            print(f"    {metric}: {vals}")

    if innov:
        print(f"\n  Competition — Innovation (15%):")
        for metric, modes in innov.items():
            vals = ", ".join(f"{mode}={val}" for mode, val in modes.items())
            print(f"    {metric}: {vals}")

    if corr:
        print(f"\n  Competition — Correctness:")
        for mode, val in corr.items():
            print(f"    {_mode_label(mode):<22} {val:.0%}")


def write_markdown_table(report: dict, out_path: str) -> None:
    """Write a Markdown comparison table suitable for competition docs."""
    lines = []
    lines.append("# SAVER-on-LMCache Benchmark Results")
    lines.append("")
    lines.append("## Geometric Mean TTFT Ratios (process-group)")
    lines.append("")
    lines.append("| Mode | Configs | TTFT Ratio (geomean) | Cache Hit (warm) | Exact Match |")
    lines.append("|------|---------|----------------------|------------------|-------------|")
    for mode in ["saver-v2", "lmcache-cpu", "apc"]:
        m = report["per_mode"].get(mode, {})
        gm = report.get("geometric_means", {}).get(mode, 0)
        if not m:
            continue
        lines.append(
            f"| {m['label']} | {m['num_configs']} | {gm:.4f} | "
            f"{m['cache_hit_warm_mean']:.1%} | {m['exact_match_rate']:.0%} |"
        )
    lines.append("")

    # Improvement summary
    saver_gm = report.get("geometric_means", {}).get("saver-v2", 0)
    lmcache_gm = report.get("geometric_means", {}).get("lmcache-cpu", 0)
    apc_gm = report.get("geometric_means", {}).get("apc", 0)
    if saver_gm > 0:
        lines.append("## Improvement Summary")
        lines.append("")
        if lmcache_gm > 0:
            pct = (1 - saver_gm/lmcache_gm) * 100
            lines.append(f"- SAVER vs LMCache-CPU: **{pct:+.1f}%** TTFT ratio improvement")
        if apc_gm > 0:
            pct = (1 - saver_gm/apc_gm) * 100
            lines.append(f"- SAVER vs vLLM APC: **{pct:+.1f}%** TTFT ratio improvement")
        lines.append("")

    # Per-config detail table
    lines.append("## Per-Configuration Detail")
    lines.append("")
    lines.append("| Context | GPU | Out | Mode | TTFT Ratio | Cache Hit | Exact Match |")
    lines.append("|---------|-----|-----|------|-----------|-----------|-------------|")
    for mode in ["saver-v2", "lmcache-cpu", "apc"]:
        if mode in report.get("_raw_entries", {}):
            for e in report["_raw_entries"][mode]:
                lines.append(
                    f"| {e['context_len']} | {e['gpu_util']} | {e['output_len']} | "
                    f"{mode} | {e['ttft_ratio']:.4f} | {e['cache_hit_warm']:.1%} | "
                    f"{'✅' if e['exact_match'] else '❌'} |"
                )

    Path(out_path).write_text("\n".join(lines))
    print(f"  Markdown report: {out_path}")


def main():
    import argparse
    p = argparse.ArgumentParser(description="Analyse SAVER benchmark results")
    p.add_argument("path", nargs="?", default="tmp/saver_bench/matrix_results.json",
                   help="Path to matrix_results.json")
    p.add_argument("--markdown", type=str, default="",
                   help="Write Markdown table to this path")
    args = p.parse_args()

    results = load_results(args.path)
    if not results:
        print("No valid results found.")
        return
    report = analyse(results)
    print_report(report)

    if args.markdown:
        write_markdown_table(report, args.markdown)
    # Save report
    out = Path("tmp/saver_bench/analysis_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n  Full report: {out}")


if __name__ == "__main__":
    main()
