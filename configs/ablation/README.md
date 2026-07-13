# 消融实验入口

本目录不再保存空YAML占位文件。当前benchmark通过`--ablation`将明确的开关写入vLLM connector配置，避免文档和实际CLI分叉。

## 消融变体

| 变体 | 配置 | 验证目标 | 文件 |
|------|------|---------|------|
| V0 | 完整SAVER-v2 | 基线 | — |
| V1 | Ghost+FTRL关闭 | 在线学习贡献 | `--ablation no_ghost_ftrl` |
| V2 | 准入门控关闭 | 门控贡献 | `--ablation no_admission` |
| V3 | 强制驱逐关闭 | 持续反馈贡献 | `--ablation no_force_eviction` |
| V4 | 无multi_layer_transfer | GPU内核贡献 | `--ablation no_mlt` |

## 使用方式

```bash
# 以完整系统作为同一环境、同一workload的对照，再逐项关闭。
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 \
    --ablation no_ghost_ftrl
```

## 消融基准配置

```
为每个模型选择可稳定运行的高压点，并锁定模型、GPU/CPU预算、seed、workload、repetitions和输出目录。当前4B配置可从`ctx=4096, gpu=0.40, out=16`开始，必须先验证正确性再扩大矩阵。
```

## 当前状态

当前四个开关均已实现，但尚未形成可用于最终结论的完整原生Linux消融结果。每次消融需同时记录绝对性能、正确性、外部命中、系统开销和策略计数；不得只用单个汇总比值宣称组件收益。
