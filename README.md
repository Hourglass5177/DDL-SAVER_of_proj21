# DDL-SAVER：面向AI推理负载的异构KVCache存储管理

2026年全国大学生计算机系统能力大赛OS功能挑战赛道，赛题`proj21`。

## 当前主线

SAVER-on-LMCache：LMCache提供存储管线（数据面），SAVER提供策略引擎（控制面）——Ghost+FTRL在线学习驱逐、三级全链路、KV Cache压缩、可解释8维评分。

## 当前状态（2026-06-30）

```bash
python -m pytest -q  # 87 passed
```

**核心能力**：
- **Ghost+FTRL在线学习闭环已完全激活**：Ghost=3962, FTRL=75, eviction=2866
- **MLT D2H bulk save**：coldTTFT 200→120ms (-40%)，warmTTFT 75→59ms (-21%)
- **缓存命中率已修复**：warm hit rate 92%（之前 0%）
- **21 个 Bug 已修复**（BUG 1-21），详见 `experiments/BENCHMARK_PITFALLS.md`
- 三级全链路：GPU→CPU驱逐 + CPU→SSD降级
- KV Cache压缩：KIVI非对称8-bit / 4-bit，端到端验证通过
- 8种workload：含3种对抗模式
- 15段手写技术filler + Qwen3 tokenizer精确token计量
- 多模式基线：saver-v2 / saver / lmcache-cpu / apc / native
- 开发环境：WSL2 RTX 4060 Laptop 8GB；正式验证：**AutoDL RTX 4090 24GB + 90GB RAM 原生Linux**

**主力模型**：Qwen3-4B (8GB)，通过gpu_util=0.35-0.50调校驱逐压力（8B在24GB GPU上OOM）。

**Ghost+FTRL闭环**：
- Scheduler 侧 Coordinator 记录驱逐 → Worker 侧 `_track_accesses` 检测 ghost 命中
- GhostTracker 和 FTRLLearner 为 class-level 共享单例，确保跨 scheduler/worker 实例命中
- 8 维特征评分 + FTRL per-position-group 权重更新

**60 配置矩阵结果**：
- 60/60 rows, 0 errors, 5 OOM skips
- lmcache-cpu/apc/native: 11/11 exact_match ✅
- saver/saver-v2: 2/11 exact_match（低 gpu_util + 高 ctx 时丢失）

**13 个 Bug 已修复**（BUG 1-13），详见 `experiments/BENCHMARK_PITFALLS.md`。

**GPU Copy Adapter体系**：

| Adapter | 状态 | 说明 |
|---------|------|------|
| BatchedCppCopyAdapter | ✅ 默认 | C++ cudaMemcpyAsync, 52ms warm |
| multi_layer_kv_transfer | ⚠️ 已绕过 | CUDA 13.0+r580 hang，改unpack+BatchedCppCopyAdapter |
| BatchedMemcpyAdapter | ✅ 已修复 | ctypes+cudaMemcpyAsync |
| PinnedStreamCopyAdapter | ✅ 可选 | 56ms |
| PerLayerCopyAdapter | ✅ fallback | 72ms |

## 目录

| 路径 | 作用 |
|------|------|
| `src/saver/engine/` | 协调器+驱逐引擎 (Ghost+FTRL) |
| `src/saver/scoring/` | 8维特征+Ghost追踪+FTRL学习 |
| `src/saver/runtime/` | catalog (统一块状态) + admission + policy engine |
| `src/saver/dataplane/` | GPU copy adapters + CPU payload store |
| `src/saver/compression/` | KV Cache量化压缩 |
| `src/saver/telemetry/` | SAVERMetrics (跨进程 file-based) |
| `src/integration/vllm/` | vLLM Connector (v1 + v2) |
| `experiments/` | Benchmark脚本+指导文档+踩坑记录 |

## 常用命令

```bash
conda activate proj21-vllm
python -m pytest -q                                    # 85 passed
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2      # AutoDL原生Linux
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl  # WSL2
python src/runtime/saver_bench.py --matrix --quick                       # 60配置矩阵
python src/runtime/saver_bench.py --workload tier_stress                 # 三级压力
```
