# DDL-SAVER：面向AI推理负载的异构KVCache存储管理

2026年全国大学生计算机系统能力大赛OS功能挑战赛道，赛题`proj21`。

## 当前主线

SAVER-on-LMCache：LMCache提供存储管线（数据面），SAVER提供策略引擎（控制面）——Ghost+FTRL在线学习驱逐、三级全链路、KV Cache压缩、可解释8维评分。

## 当前状态（2026-06-28）

```bash
python -m pytest -q  # 85 passed
```

**核心能力**：
- Ghost+FTRL在线学习闭环（ghost=8, FTRL=8, eviction=8 per config）
- 三级全链路：GPU→CPU驱逐 + CPU→SSD降级
- KV Cache压缩：KIVI非对称8-bit / 4-bit，端到端验证通过（exact_match=true）
- 8种workload：含3种对抗模式（prefix_fork / recency_trap / hot_prefix_then_noise）
- 15段手写技术filler + Qwen3 tokenizer精确token计量（HotMigrate式）
- 多模式基线：saver-v2 / lmcache-cpu / apc / native
- multi_layer_kv_transfer：代码就绪，WSL2自动关闭，Ubuntu原生Linux自动启用

**GPU Copy Adapter体系**：

| Adapter | 状态 | 说明 |
|---------|------|------|
| BatchedCppCopyAdapter | ✅ 默认 | C++ cudaMemcpyAsync, 52ms warm |
| multi_layer_kv_transfer | ⚠️ 实验 | WSL2 CUDA hang, Linux自动启用 |
| BatchedMemcpyAdapter | ✅ 已修复 | ctypes+cudaMemcpyAsync |
| PinnedStreamCopyAdapter | ✅ 可选 | 56ms |
| PerLayerCopyAdapter | ✅ fallback | 72ms |

## 目录

| 路径 | 作用 |
|------|------|
| `src/saver/engine/` | 协调器+驱逐引擎 (Ghost+FTRL) |
| `src/saver/scoring/` | 8维特征+Ghost追踪+FTRL学习 |
| `src/saver/runtime/` | catalog (统一块状态) |
| `src/saver/dataplane/` | GPU copy adapters + CPU payload store |
| `src/saver/compression/` | KV Cache量化压缩 |
| `src/saver/telemetry/` | SAVERMetrics |
| `src/integration/vllm/` | vLLM Connector |
| `experiments/` | Benchmark脚本+EXPERIMENT_GUIDE |

## 常用命令

```bash
conda activate proj21-vllm
python -m pytest -q                                    # 85 passed
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2
python src/runtime/saver_bench.py --workload tier_stress --wsl
python src/runtime/saver_bench.py --matrix --quick      # 矩阵
python src/runtime/saver_bench.py --compression          # KIVI压缩
```
