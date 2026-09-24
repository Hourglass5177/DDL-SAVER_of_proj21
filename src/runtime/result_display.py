"""Small, dependency-free renderers for saved DDL-SAVER results."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


SYSTEM_ORDER = ("saver", "lmcache", "native", "vllm_apc")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"无法读取结果文件 {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"结果文件应为 JSON 对象: {path}")
    return payload


def _get(payload: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(payload, dict):
            return None
        payload = payload.get(key)
    return payload


def _number(value: Any, digits: int = 2, *, scale: float = 1.0) -> str:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "N/A"
    number = float(value) * scale
    return f"{number:.{digits}f}" if math.isfinite(number) else "N/A"


def _gib(value: Any) -> str:
    amount = _number(value, scale=1 / 1024**3)
    return "N/A" if amount == "N/A" else f"{amount} GiB"


def render_result(path: Path) -> str:
    """Render one saved native result without importing the inference runner."""
    result_path = path / "result.json" if path.is_dir() else path
    result = _read_json(result_path)
    if not isinstance(result.get("requests"), dict):
        raise ValueError(f"不是 native result.json（缺少 requests）: {result_path}")
    successful = _get(result, "requests", "successful")
    total = _get(result, "requests", "total")
    successful_text = str(successful) if isinstance(successful, int) else "N/A"
    total_text = str(total) if isinstance(total, int) else "N/A"
    physical = result.get("scored_physical_prefix_reuse")
    hit = _number(_get(physical, "continuous_reuse_rate"), scale=100)
    hit_text = f"{hit}%" if hit != "N/A" else "N/A"
    reused = _get(physical, "continuous_reused_tokens")
    eligible = _get(physical, "eligible_tokens")
    if hit != "N/A" and isinstance(reused, int) and isinstance(eligible, int):
        hit_text += f" （{reused}/{eligible} 词元）"
    throughput = _number(_get(result, "scored_requests", "total_token_throughput"), 1)
    ttft = _number(_get(result, "request_performance", "ttft_s", "mean"), scale=1000)
    duration = _number(_get(result, "requests", "duration_s"))
    cpu = _number(_get(result, "resources", "process_tree", "cpu_cores_mean"))
    rss = _gib(_get(result, "resources", "process_tree", "rss_peak_bytes"))
    gpu = _gib(_get(result, "resources", "gpu_process_memory", "memory_peak_bytes"))
    ssd = _gib(_get(result, "resources", "storage_footprint", "allocated_peak_bytes"))
    return "\n".join((
        "┌──────────────── DDL-SAVER 演示结果 ────────────────┐",
        f"  请求完成          {successful_text}/{total_text} 成功",
        f"  连续物理命中率    {hit_text}（计分请求）",
        f"  计分区间吞吐量    {throughput} 词元/秒（成功请求）",
        f"  平均首词元延迟    {ttft} 毫秒（全部正式请求，不含调度滞后）",
        f"  请求回放耗时      {duration} 秒",
        f"  平均处理器占用    {cpu} 核",
        f"  峰值常驻内存      {rss}",
        f"  峰值显存          {gpu}",
        f"  峰值固态硬盘占用  {ssd}",
        f"  完整结果文件      {result_path}",
        "└───────────────────────────────────────────────────┘",
    ))


def render_summary(path: Path, catalog: str | None = None) -> str:
    """Render archived per-scenario metrics, preserving missing values."""
    summary = _read_json(path)
    scenarios = summary.get("scenarios")
    if not isinstance(scenarios, dict):
        raise ValueError(f"不是 final-matrix-summary.json（缺少 scenarios）: {path}")
    if catalog is not None and catalog not in scenarios:
        raise ValueError(f"汇总中没有场景 {catalog}；可选：{', '.join(scenarios)}")
    order = (catalog,) if catalog else tuple(summary.get("scenario_order", ())) + tuple(
        summary.get("guardrail_order", ())
    )
    lines = ["DDL-SAVER 8+2 历史汇总（逐场景展示；无跨场景平均）"]
    for scenario_id in order:
        scenario = scenarios.get(scenario_id)
        if not isinstance(scenario, dict) or not isinstance(scenario.get("systems"), dict):
            raise ValueError(f"汇总场景缺少 systems: {scenario_id}")
        lines.append(f"\n{scenario.get('short_label', scenario_id)}（{scenario_id}）")
        lines.append("  系统       状态           成功/计分    命中(计分)   吞吐tok/s(计分)  TTFT毫秒(全部正式)  有效容量倍率")
        for arm in SYSTEM_ORDER:
            system = scenario["systems"].get(arm, {})
            status = system.get("status", "N/A")
            success = system.get("successful_requests")
            scored = system.get("scored_requests")
            count = f"{success}/{scored}" if isinstance(success, int) and isinstance(scored, int) else "N/A"
            hit = _number(system.get("cache_hit_rate"), scale=100)
            hit = f"{hit}%" if hit != "N/A" else hit
            throughput = _number(system.get("throughput_tokens_per_second"), 1)
            ttft = _number(system.get("mean_ttft_ms"))
            factor = _number(system.get("effective_context_factor"), 3)
            factor = f"{factor}×" if factor != "N/A" else factor
            lines.append(
                f"  {arm:<10} {status:<14} {count:<12} {hit:<12} {throughput:<17} {ttft:<22} {factor}"
            )
    return "\n".join(lines)
