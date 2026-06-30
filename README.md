# DDL-SAVER：面向AI推理负载的异构KVCache存储管理

2026年全国大学生计算机系统能力大赛OS功能挑战赛道，赛题`proj21`。

## 核心设计

SAVER-on-LMCache：LMCache提供存储管线（数据面），SAVER提供策略引擎（控制面）——Ghost+FTRL在线学习驱逐、三级全链路、KV Cache压缩、可解释8维评分。

```
Save:  save_kv_layer (defer) → wait_for_save → MLT D2H kernel → packed buffer → CPU
Load:  APC命中 (GPU内) — 快 / SAVER fallback → CPU→GPU transfer (已通过验证)
Evict: Ghost+FTRL 8维评分 → Coordinator 分级保护 → CPU→SSD 降级
```

## 当前状态（2026-07-01）

```bash
python -m pytest -q  # 87 passed
```

- **22 个 Bug 已修复**（详见 `experiments/BENCHMARK_PITFALLS.md`）
- 开发环境：WSL2 RTX 4060 Laptop 8GB
- 正式环境：**AutoDL RTX 4090 24GB + 90GB RAM**

## Phase B 核心矩阵（128配置）

| 指标 | SAVER-v2 | LMCache-cpu |
|------|----------|-------------|
| 冷TTFT | **226ms** | 253ms |
| 温TTFT | 73ms | 66ms |
| 吞吐 | 2608 t/s | 2552 t/s |
| exact_match | 28/28 ✅ | 28/28 ✅ |

SAVER 冷延迟领先 10.7%，优势随 context 增大单调递增（ctx=8192 时快 73ms）。

## Phase C 压缩矩阵（80配置）

per_tensor 8-bit 压缩：冷延迟 225ms，吞吐 3544 t/s，对正确性零影响。

## 技术亮点

| 模块 | 说明 |
|------|------|
| MLT D2H bulk save | 36层单次 kernel 完成 GPU→CPU，替代逐层 `.cpu()` |
| Ghost+FTRL 在线学习 | 8维评分 + counterfactual regret + per-group FTRL 权重更新 |
| 准入门控 | `_compute_cpu_pressure` 驱动，拒绝 93% 一次性 filler，保护共享 prefix |
| KV Cache 压缩 | per_tensor 8-bit 对称量化，端到端验证通过 |
| 三级存储 | GPU→CPU 驱逐 + CPU→SSD 降级 |
| 8种 workload | 含 prefix_fork / recency_trap / hot_prefix_then_noise 对抗模式 |

## 目录

| 路径 | 作用 |
|------|------|
| `src/saver/engine/` | 协调器 + Ghost+FTRL 驱逐引擎 |
| `src/saver/scoring/` | 8维特征 + Ghost 追踪 + FTRL 学习 |
| `src/saver/runtime/` | catalog (块状态机) + admission + policy engine |
| `src/saver/dataplane/` | GPU copy adapter + CPU payload store |
| `src/saver/compression/` | KV Cache 量化压缩 |
| `src/saver/telemetry/` | SAVERMetrics 跨进程监控 |
| `src/integration/vllm/` | vLLM Connector (v1 + v2) |
| `experiments/` | Benchmark + 结果 + 踩坑记录 |

## 常用命令

```bash
conda activate proj21-vllm
python -m pytest -q                                         # 87 passed
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2
python src/runtime/saver_bench.py --matrix --quick           # 核心矩阵
python src/runtime/saver_bench.py --final-matrix             # 决赛矩阵
python src/runtime/saver_bench.py --expansion-sweep          # 上下文扩展
```
