# 当前开发交接

最后更新：2026-06-24（48配置benchmark矩阵完成 + P0/P1/P2全面修复）

## 项目状态总览

gzy分支，428测试通过。SAVERConnector已通过真实Qwen3-1.7B + vLLM 0.23.0端到端验证，48配置benchmark矩阵已完成，对比LMCache CPU和vLLM APC两种外部基线。P0/P1/P2代码缺陷已全部修复（async保存、metadata缓存、块生命周期泄漏、GPU自动检测等）。

**SAVER三级存储系统当前处于真实运行状态，可以证明：**
- 请求门控抑制APC → SAVER优先提供外部KV
- 重启后从文件恢复KV → 输出与冷启动完全一致
- 在GPU驱逐压力下warm TTFT为cold的53%（bp=0.55, ctx=4096）

## 已完成

### SAVERConnector真实系统闭环（2026-06-24确认）

| 验证项 | 证据 |
|--------|------|
| 真实Qwen3-1.7B + vLLM 0.23.0运行 | 多次完整smoke+benchmark |
| save_kv_layer保存完整block | 224 .pt文件（8块×28层） |
| get_num_new_matched_tokens正命中 | External prefix cache hit 46% |
| build_connector_meta传递load计划 | stored_token_ids正确 |
| start_load_kv回填KV cache | APC清空后重启，输出完全一致 |
| HTTP 200，输出正确 | 多次验证 |

### 请求门控（scheduler_patch.py）

Monkey-patch vLLM scheduler，让connector在APC之前被查询。已验证有效（APC hit rate从正常值降为0%，External hit rate从0%升为46%）。

### Async保存（async_saver.py）

后台线程池将torch.save+manifest更新移出attention前向传播。预期cold TTFT降低~50%。

### 48配置benchmark矩阵

Qwen3-1.7B, ctx=1024/2048/4096, gpu=0.55/0.65/0.75, 短/长答案, 3种模式对比。

```
SAVER (CPU+SSD): ttft_ratio=0.531, warm=151ms, cold=319ms
LMCache CPU:     ttft_ratio=0.345, warm=50ms,  cold=177ms
vLLM APC:        ttft_ratio=0.544, warm=54ms,  cold=127ms
```

SAVER最佳场景：ctx=4096 bp=0.55 → ttft_ratio=0.284

### P0/P1/P2代码修复

8文件，+259/-66行（见progress/027）。

## 关键目录

| 目录 | 作用 |
|------|------|
| `src/saver/` | 自有三级存储系统核心 |
| `src/integration/vllm/` | vLLM Connector适配层（connector, payload_store, block_planner, async_saver, scheduler_patch, metrics, saver_workload） |
| `src/policy/` | LMCache策略兼容层，保留作外部基线 |
| `src/runtime/` | benchmark（saver_bench.py, saver_analyse.py），SSD闸门，旧LMCache工具 |
| `tests/test_saver/` | 三级存储核心测试（12个） |

## 待办

### 🔴 最优先
1. 重新跑benchmark验证async保存优化（预期cold TTFT -50%）
2. SSD层端到端loading验证（当前仅CPU层在connector中活跃）
3. 完整对比报告（SAVER vs LMCache vs APC四项比赛指标）

### 🟡 重要
4. 系统开销分析文档
5. 消融实验（gate off, FTRL off, SSD off）
6. 比赛PPT和演示视频

### 🟢 增强
7. 安全tensor格式（weights_only/safetensors）
8. NUMA感知CPU分配
9. 多GPU支持

## 常用命令

```bash
# 测试
python -m pytest tests/test_saver -q
python -m pytest -q

# Benchmark smoke
python src/runtime/saver_bench.py --smoke

# 单配置测试
python src/runtime/saver_bench.py --model Qwen/Qwen3-1.7B \
    --context-len 2048 --gpu 0.55 --output-len 16

# 完整矩阵
python src/runtime/saver_bench.py --matrix

# 分析结果
python src/runtime/saver_analyse.py tmp/saver_bench/matrix_results.json
```
