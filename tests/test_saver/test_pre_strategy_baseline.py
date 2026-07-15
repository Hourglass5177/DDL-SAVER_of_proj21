"""聚焦测试：run_pre_strategy_baseline.py 网格收集与去重。"""
import sys
from pathlib import Path

# 直接执行脚本中的 _collect_grids 和相关常量
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.run_pre_strategy_baseline import (
    _aggregate_runs, _collect_grids, _grid_key, _config_key, _percentiles,
    C_SHORT, C_MID, C_LONG, P_LOW, P_MID, P_HIGH,
    OUT_SHORT, OUT_LONG, MAIN_MODES, MATRIX_E_ABLATIONS,
)


def test_aggregate_excludes_failed_gates_and_keeps_tail_latency():
    good = {
        "status": "ok",
        "metrics": {
            "avg_ttft_cold_ms": 100.0,
            "avg_ttft_warm_ms": 50.0,
            "throughput_tok_s": 1000.0,
        },
        "samples": {
            "cold_ttft": {"count": 10, "p95": 140.0, "p99": 160.0},
            "warm_ttft": {"count": 2, "p95": 70.0, "p99": 75.0},
        },
        "validation": {"exact_match": True},
    }
    failed = {
        "status": "failed_gate",
        "metrics": {
            "avg_ttft_cold_ms": 1.0,
            "avg_ttft_warm_ms": 1.0,
            "throughput_tok_s": 99999.0,
        },
        "validation": {"exact_match": False},
    }

    aggregate = _aggregate_runs([good, failed])

    assert aggregate["num_ok"] == 1
    assert aggregate["num_failed"] == 1
    assert aggregate["cold_ttft_ms"]["median"] == 100.0
    assert aggregate["cold_ttft_p95_ms"]["median"] == 140.0
    assert aggregate["warm_ttft_p99_ms"]["median"] == 75.0


def test_grid_dedup():
    """网格去重：A矩阵与B/C的交集不重复计算。"""
    grids = _collect_grids()
    assert len(grids) > 0, "网格不应为空"

    # 检查 (ctx, gpu, out, wl, mode, ablation) 组合唯一
    # grid tuple: (matrix_id, ctx, gpu, out, wl, mode, ablation)
    combos = set()
    for matrix_id, ctx, gpu, out, wl, mode, ablation in grids:
        combo = (ctx, gpu, out, wl, mode, ablation or "")
        assert combo not in combos, f"重复网格: {combo}"
        combos.add(combo)

    # A矩阵应有 C_mid/P_mid/out=16/multi_round × 4 modes
    a_mid = [(ctx, gpu, out, wl, mode, ab)
             for mid, ctx, gpu, out, wl, mode, ab in grids
             if mid == "A" and ctx == C_MID]
    assert len(a_mid) == 4, f"A矩阵 C_mid 应有 4 个 mode，实际 {len(a_mid)}"

    # E矩阵应只有 saver-offload
    e_grids = [(ctx, gpu, out, wl, mode, ab)
               for mid, ctx, gpu, out, wl, mode, ab in grids
               if mid == "E"]
    for _, _, _, _, mode, _ in e_grids:
        assert mode == "saver-offload", f"E矩阵只应有 saver-offload，实际 {mode}"

    # E矩阵应有 2 个消融变体（full 被 B 去重）
    assert len(e_grids) == 2, f"E矩阵应有 2 个消融变体(full被去重)，实际 {len(e_grids)}"


def test_config_key_format():
    """配置键格式包含所有关键参数。"""
    key = _config_key("saver-offload", 2048, 0.40, 16, "multi_round", 42, None)
    assert "saver-offload" in key
    assert "2048" in key
    assert "0.4" in key or "0.40" in key
    assert "42" in key

    key_ab = _config_key("saver-offload", 2048, 0.40, 16, "multi_round", 42, "no_ghost_ftrl")
    assert "no_ghost_ftrl" in key_ab


def test_grid_key_dedup():
    """_grid_key 不包含 seed 和 ablation，用于跨种子去重。"""
    k1 = _grid_key(2048, 0.40, 16, "multi_round")
    k2 = _grid_key(2048, 0.40, 16, "multi_round")
    assert k1 == k2


def test_percentiles():
    """分位数计算正确。"""
    vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    p = _percentiles(vals)
    assert p["count"] == 5
    assert p["mean"] == 3.0
    assert p["p50"] == 3.0
    assert 4.0 <= p["p95"] <= 5.0
    assert 4.0 <= p["p99"] <= 5.0

    # 空列表
    p_empty = _percentiles([])
    assert p_empty["count"] == 0


def test_calibration_constants():
    """校准常量一致性。"""
    assert C_SHORT < C_MID < C_LONG, "context 应递增"
    assert P_HIGH < P_MID < P_LOW, "gpu_util 越低压力越高"
    assert OUT_SHORT < OUT_LONG
    assert len(MAIN_MODES) == 4
    assert "saver-offload" in MAIN_MODES
    assert "lmcache-cpu" in MAIN_MODES
    assert "apc" in MAIN_MODES
    assert "native" in MAIN_MODES
    assert len(MATRIX_E_ABLATIONS) == 3


def test_matrix_a_has_all_contexts():
    """A矩阵覆盖全部三个上下文档位。"""
    grids = _collect_grids()
    a_contexts = set()
    for mid, ctx, gpu, out, wl, mode, ab in grids:
        if mid == "A":
            a_contexts.add(ctx)
    assert C_SHORT in a_contexts
    assert C_MID in a_contexts
    assert C_LONG in a_contexts


def test_formal_matrix_excludes_workloads_without_single_reference_semantics():
    workloads = {grid[4] for grid in _collect_grids()}
    assert "anchor_loop" not in workloads


def test_matrix_b_has_all_pressures():
    """B矩阵覆盖全部三个压力档位（P_mid 可能被 A 矩阵去重）。"""
    grids = _collect_grids()
    b_pressures = set()
    for mid, ctx, gpu, out, wl, mode, ab in grids:
        if mid == "B":
            b_pressures.add(gpu)
    # B 中的 P_MID 被 A 去重后会缺失，这是正确的
    assert P_LOW in b_pressures, f"B 应有 P_low={P_LOW}"
    assert P_HIGH in b_pressures, f"B 应有 P_high={P_HIGH}"
    # P_MID 可能已由 A 收集，所以不强制要求在 B 中出现
    assert len(b_pressures) >= 2, f"B 至少应有 2 个压力档位，实际 {b_pressures}"
