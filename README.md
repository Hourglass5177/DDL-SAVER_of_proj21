# DDL-SAVER：面向AI推理负载的异构KVCache存储管理

2026年全国大学生计算机系统能力大赛OS功能挑战赛道，赛题`proj21`。

## 当前主线

SAVER-on-LMCache：LMCache提供存储管线（数据面），SAVER提供策略引擎（控制面）——Ghost+FTRL在线学习驱逐、三级全链路、可解释8维评分。

## 当前状态（2026-06-27）

```bash
python -m pytest -q  # 39 passed
```

核心能力：
- Ghost+FTRL在线学习闭环（ghost=8, FTRL=8, eviction=8 per config）
- 三级全链路：GPU→CPU驱逐 + CPU→SSD降级
- 32MB CPU pool (HotMigrate式) 强制频繁驱逐
- 多轮multi_round benchmark (5轮) 支持ghost累积
- 全部比赛指标采集：性能/系统开销/创新/工程质量

GPU Copy Adapter体系：
| Adapter | 状态 | 说明 |
|---------|------|------|
| BatchedCppCopyAdapter | ✅ 默认 | C++ cudaMemcpyAsync, 52ms warm |
| PinnedStreamCopyAdapter | ✅ 可选 | 56ms |
| BatchedMemcpyAdapter | ✅ 已修复 | ctypes+cudaMemcpyAsync |
| PerLayerCopyAdapter | ✅ fallback | 72ms 最稳定 |
| multi_layer_kv_transfer | ⚠️ 实验 | WSL2 CUDA hang, 默认关闭 |

## 目录

| 路径 | 作用 |
|------|------|
| `src/saver/engine/` | 协调器+驱逐引擎 (Ghost+FTRL) |
| `src/saver/scoring/` | 8维特征+Ghost追踪+FTRL学习 |
| `src/saver/runtime/` | catalog (统一块状态) |
| `src/saver/dataplane/` | GPU copy adapters + CPU payload store |
| `src/saver/telemetry/` | SAVERMetrics 可观测系统 |
| `src/integration/vllm/` | vLLM Connector (SAVERConnectorV2) |
| `tests/test_saver/` | 39 passed |

## 常用命令

```bash
conda activate proj21-vllm
python -m pytest -q                          # 39 passed
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl
python src/runtime/saver_bench.py --workload tier_stress --connector-mode saver-v2 --wsl
python src/runtime/saver_bench.py --workload multi_round --connector-mode saver-v2 --wsl
```

## 下一步

1. 消融实验（队友策略层稳定后）
2. 系统开销报告
3. 比赛PPT + 演示视频
