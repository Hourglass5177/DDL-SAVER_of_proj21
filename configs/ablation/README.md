# 消融实验配置（占位）

日期：2026-06-27　　|　　状态：待队友策略层调优完成后启用

## 消融变体

| 变体 | 配置 | 验证目标 | 文件 |
|------|------|---------|------|
| V0 | 完整SAVER-v2 | 基线 | — |
| V1 | Ghost+FTRL关闭 | 在线学习贡献 | `ghost_ftrl_off.yaml` |
| V2 | 准入门控关闭 | 门控贡献 | `gate_off.yaml` |
| V3 | 强制驱逐关闭 | 持续反馈贡献 | `force_off.yaml` |
| V4 | 无multi_layer_transfer | GPU内核贡献 | `no_mlt.yaml` |
| V5 | 纯LRU(无SAVER策略) | 整体策略贡献 | `lru_baseline.yaml` |

## 使用方式

```bash
# 消融运行示例
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 \
    --kv-connector-config configs/ablation/ghost_ftrl_off.yaml
```

## 消融基准配置

```
ctx=4096, gpu=0.55, out=16 — 最大驱逐压力点
```

## 当前状态

队友李金轩和沈茜琳正在对策略层做最后调整优化。以下参数可能变化：
- FTRL的eta和update_interval
- Ghost的blame_top_k和max_registry
- 强制驱逐的interval和ratio
- 准入门控的阈值

待策略层稳定后，补充各消融变体的具体yaml配置。
