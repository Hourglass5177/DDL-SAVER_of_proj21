# 复现说明

## 环境

```bash
conda activate proj21-vllm
# Python 3.12, vLLM 0.23.0, LMCache 0.4.7, PyTorch 2.11/CUDA 13
```

**开发环境**：WSL2, NVIDIA GeForce RTX 4060 Laptop GPU 8GB
**正式验证环境**：AutoDL云电脑, NVIDIA GeForce RTX 4090 24GB + 90GB RAM, 原生Linux (CUDA 13.0, driver 580.82.07)

## 测试

```bash
python -m pytest tests/test_saver -q     # 138 passed
```

## WSL2 与 AutoDL 命令差异

```bash
# WSL2 本机开发
/usr/lib/wsl/lib/nvidia-smi
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --model Qwen/Qwen3-4B

# AutoDL / 原生 Ubuntu
nvidia-smi
export HF_ENDPOINT=https://hf-mirror.com
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --model Qwen/Qwen3-4B
```

## 真实vLLM测试

默认主力模型: Qwen3-4B (8GB)。8B模型在24GB GPU上OOM（vLLM V1额外开销），已删除。

模型不是硬编码。`--model`是逻辑模型ID，用于结果记录和OpenAI API请求；`--model-path`是vLLM实际加载位置，可以是HuggingFace模型ID、本地snapshot目录或自定义模型目录。默认不传`--model-path`，此时直接加载`--model`。

```bash
# smoke (快速正确性)
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --model Qwen/Qwen3-4B

# 使用本地模型目录
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 \
  --model Qwen/Qwen3-4B \
  --model-path /root/autodl-tmp/models/Qwen3-4B

# v1对照
python src/runtime/saver_bench.py --smoke --connector-mode saver --model Qwen/Qwen3-4B

# LMCache基线
python src/runtime/saver_bench.py --smoke --connector-mode lmcache-cpu --model Qwen/Qwen3-4B

# 高压矩阵
python src/runtime/saver_bench.py --matrix

# 快速矩阵 (仅out=16)
python src/runtime/saver_bench.py --matrix --quick

# 决赛综合矩阵和上下文扩展
python src/runtime/saver_bench.py --final-matrix
python src/runtime/saver_bench.py --expansion-sweep
```

矩阵运行可在`configs/benchmark.yaml`中配置：

```yaml
model: Qwen/Qwen3-4B
# model_path: /root/autodl-tmp/models/Qwen3-4B
# model_paths:
#   "Qwen/Qwen3-4B": /root/autodl-tmp/models/Qwen3-4B
```

非Qwen模型建议同时在`model_params`里补充`model_mib`、`num_layers`、`num_kv_heads`、`head_dim`和`bytes_per_token`。如果本地目录含HuggingFace`config.json`，benchmark会尝试自动推断KV几何；若无法确定权重大小，会提示补充`model_mib`以保证GPU压力估算准确。

## Qwen3-4B 压力调校

通过降低 gpu_memory_utilization 制造与更大模型等效的驱逐压力：

| gpu_util | KV空间 | 压迫等级 | 适用场景 |
|----------|--------|----------|---------|
| 0.35 | 4,660 tok | 🔥极限 | ctx≤2048，极端驱逐 |
| 0.40 | 18,641 tok | ⚡高压 | ctx≤4096 (max_seqs=2) |
| 0.45 | 32,622 tok | 🔶中压 | ctx≤4096 (max_seqs=4) |
| 0.50 | 46,603 tok | 🔶中压 | ctx≤8192 |

## Workload类型

| workload | 说明 |
|----------|------|
| prefix_reuse | 基础正确性（warmup→fill→recovery） |
| tier_stress | 三级全链路（GPU→CPU→SSD, 20 filler） |
| multi_round | 5轮多轮学习（Ghost+FTRL累积反馈） |
| prefix_fork | 分叉模式（保护共享前缀） |
| recency_trap | LRU陷阱（Ghost+FTRL碾压LRU） |
| hot_prefix_then_noise | 热点+噪声混合 |
| anchor_loop | 重复热点锚定 |
| prefix_bomb | 大量不同前缀轰炸 |

## 环境注意事项

- **AutoDL 网络限制**：`AutoTokenizer.from_pretrained`必须加`local_files_only=True`，否则可能因访问huggingface.co阻塞。`saver_workload.py`已加本地优先、超时和fallback。
- **HF_ENDPOINT**：`_start_server` 已自动设置 `HF_ENDPOINT=https://hf-mirror.com`（国内镜像），server 子进程可正常访问。
- **LMCache 验证**：LMCache 0.4.7 在 CUDA 13.0 + driver 580 上 **完全正常**。`lmcache-cpu` smoke (22/22) + multi_round (106/106) 均通过。
- **packed payload**：SAVERConnectorV2默认启用，save端直接写`KV_2LTD` contiguous buffer；`enable_packed_payload=false`仅用于回归/消融。
- **MLT默认策略**：原生Linux默认启用`multi_layer_kv_transfer`，但默认同步等待kernel完成；`async_multi_layer_transfer=true`只用于性能消融，不能作为 correctness baseline。

## v2已知限制

- `multi_layer_kv_transfer`异步零同步路径只用于消融；默认路径优先保证真实回填后再返回命中。
- **Ghost+FTRL 需要 scheduler/worker 共享 GhostTracker**：vLLM 为不同 role 创建独立 Connector 实例。GhostTracker 和 FTRLLearner 已改为 class-level 共享单例（BUG 13, commit `40619b7`）。
- **GPU 必须饱和才能触发驱逐**：`max_model_len` 设为 `clen+olen+64`（非 `+512`），`max_num_seqs` 动态计算（目标 GPU≥85%），filler 数量根据实际容量自适应。否则 vLLM 永不驱逐 → SAVER save 不触发 → catalog 空。
- **结果口径**：最终性能和上下文扩展数据以队友统一清洗后的矩阵结果为准。README中保留数据占位，避免引用旧矩阵结论。
