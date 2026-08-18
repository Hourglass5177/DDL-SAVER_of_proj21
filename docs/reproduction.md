# 环境与复现

本文是环境安装和正式实验复现的唯一入口。正式链路为：注册 workload → business matrix driver →
四系统 registry → common native profile → vLLM/SAVER → raw scorecard。SAVER 内部固定使用
`LRU + reuse_prefix` 双专家 Regret2。

## 1. 正式环境

正式矩阵使用以下配置：

| 项目 | 配置 |
|---|---|
| 操作系统 | Ubuntu 22.04 Linux |
| GPU | 单卡 RTX 5090D 32GB |
| CPU / 内存 | 24 vCPU / 90GB 可分配内存 |
| Python | 3.12 |
| PyTorch | 2.11.0，CUDA 13.0 wheel |
| vLLM / LMCache | 0.23.0 / 0.4.7 |
| FlashInfer | 0.6.12 |
| JIT CUDA compiler | 13.2，支持 SM120 |
| 模型 | `Qwen/Qwen3-4B` 本地快照，BF16 KV，16-token block |
| 正式 tier | GPU/CPU/SSD = 160/192/224 blocks |

vLLM 0.23.0 支持 Python 3.12，但 CUDA、PyTorch 与 vLLM wheel 必须匹配。RTX 5090D 上系统自带的
CUDA 12.8 `nvcc` 不能完成本环境 FlashInfer 的 SM120 JIT，因此正式运行显式使用 conda 环境中的
CUDA 13.2 compiler。

## 2. 创建环境并应用补丁

从仓库根目录执行：

```bash
conda create -n proj21-vllm python=3.12 -y
conda activate proj21-vllm
python -m pip install -r requirements-inference.txt
python -m pip install -r requirements.txt

export SAVER_REPO="$PWD"
cd "$CONDA_PREFIX/lib/python3.12/site-packages"
git apply "$SAVER_REPO/patches/vllm/v0.23.0-gpu-apc-hook.patch"
git apply "$SAVER_REPO/patches/lmcache/v0.4.7-local-disk-race.patch"
cd "$SAVER_REPO"
```

两个补丁都基于未修改的 vLLM 0.23.0、LMCache 0.4.7 wheel。vLLM 补丁提供 SAVER 所需的有界
GPU APC hook、请求抢占和 active-KV 接口；LMCache 补丁只修复 local-disk 重复异步写入竞态。

随后选择 conda 环境内的 CUDA 13.2 compiler：

```bash
export CUDA_HOME="$CONDA_PREFIX/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0
nvcc --version
```

如果镜像没有 `$CUDA_HOME/bin/nvcc`，先安装 CUDA 13.2 compiler；不要退回系统 CUDA 12.8 运行
5090D 正式实验。`VLLM_USE_FLASHINFER_SAMPLER=0` 只关闭 FlashInfer sampler，attention 仍由 vLLM
选择 FlashAttention。

最小环境核对：

```bash
python - <<'PY'
import importlib.metadata as md
import torch
for package in ("vllm", "lmcache", "flashinfer-python"):
    print(package, md.version(package))
print("torch", torch.__version__)
print("cuda runtime", torch.version.cuda)
PY
python -m src.runtime.native_runner --help
python -m experiments.run_business_benchmark --help
```

预期核心版本为 vLLM 0.23.0、LMCache 0.4.7、FlashInfer 0.6.12 和 PyTorch 2.11.0+cu130。

## 3. 模型与逻辑块校准

四系统必须使用同一个 `Qwen/Qwen3-4B` 本地快照；模型目录至少包含 `config.json`、tokenizer 配置和权重。
不要在矩阵中途替换模型目录内容。正式 `--logical-block-bytes 2359296` 来自：

```text
36 layers × 2(K/V) × 8 KV heads × 128 head dimension
× 16 tokens/block × 2 bytes(BF16) = 2359296 bytes
```

更换模型、KV dtype 或 block size 时，按实际模型配置重新计算；不能沿用正式值。可直接读取本地配置核对：

```bash
MODEL_PATH=/path/to/Qwen3-4B
python - "$MODEL_PATH" <<'PY'
import sys
from transformers import AutoConfig
c = AutoConfig.from_pretrained(sys.argv[1], local_files_only=True)
head_dim = getattr(c, "head_dim", c.hidden_size // c.num_attention_heads)
block_bytes = c.num_hidden_layers * 2 * c.num_key_value_heads * head_dim * 16 * 2
print(c.model_type, c.num_hidden_layers, c.num_key_value_heads, head_dim)
print("logical block bytes", block_bytes)
PY
```

## 4. 物化 workload

`160` 请求只用于 smoke，`800` 及以上才可进入正式 scorecard：

```bash
python -m experiments.workload_generation \
  --catalog all \
  --model-path /path/to/Qwen3-4B \
  --tier-profile tier-b16-g160-c192-s224 \
  --context-limit 8192 \
  --trace-request-count 800 \
  --pressure-intensity 1 \
  --format canonical \
  --output-dir /data/ddl-saver-workloads
```

bundle 包含 `requests.jsonl`、`manifest.json`、`events.jsonl`。正式 driver 会按同一注册定义生成每个
场景的一条 progressive-capacity 长 trace，不需要手工修改这些文件。

## 5. 正式 8+2 矩阵

结果目录必须位于仓库外，执行时源码树必须干净。先生成计划：

```bash
python -m experiments.run_business_benchmark \
  --model-path /path/to/Qwen3-4B \
  --output-root /data/ddl-saver-matrix \
  --tier-profile tier-b16-g160-c192-s224 \
  --context-limit 8192 \
  --trace-request-count 800 \
  --pressure-intensity 1 \
  --logical-block-bytes 2359296 \
  --plan-only
```

去掉 `--plan-only` 执行完整矩阵。默认顺序为 `saver`、`lmcache`、`native`、`vllm_apc`，完整
8+2 共 40 个独立 run。`--catalog`、`--arm` 可重复选择子集；`--max-runs` 只限制本次执行量，不能
把不完整矩阵写成完整 scorecard。

单场景、单系统入口为：

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/Qwen3-4B \
  --trace /data/bundle/requests.jsonl \
  --manifest /data/bundle/manifest.json \
  --events /data/bundle/events.jsonl \
  --output-dir /data/run/saver \
  --arm saver \
  --logical-block-bytes 2359296
```

其他系统只修改 `--arm`。四系统共享模型、trace、arrival、GPU blocks、请求参数与采样配置；native
显式关闭 APC，vLLM APC 为 GPU-only 容量分母，LMCache 和 SAVER 使用各自的数据层。

## 6. 结果与断点恢复

每个合格 run 至少保留：

- `result.json`：完整 argv、commit/dirty、环境、arm、geometry 和汇总；
- `inputs/`：实际执行的三份 canonical 输入；
- `requests.jsonl`：逐请求结果；
- `resource-samples.jsonl`：原始资源采样；
- `events/`：formal 物理事件和最终 quiescent 事件；
- `server.log`：完整服务日志。

scorecard 只从输入、请求结果、formal events 和资源采样重算。恢复时复用完整 output root；不要只复制
`result.json`，也不要覆盖已有不同配置的 `matrix-plan.json`。

跨请求有效上下文倍率取每个 progressive window 的 `reusable WSS × continuous physical prefix reuse
rate` 最大值，并相对同场景 GPU-only `vllm_apc` 归一化。服务合格容量是单独指标。

## 7. Active-KV 边界

active-KV 是独立单请求实验，不属于 8+2 business matrix。实现入口是 `native_runner --enable-streaming`，
但当前仓库没有把原容量搜索 trace 注册为一键矩阵，因此 `287/159 = 1.805×` 是已冻结实验结果，而不是
可由上述 8+2 命令重新推导的数值。复现新的 active-KV 容量结论时必须另行保存单请求 trace、native/SAVER
边界命令、输出 oracle 和完整原始结果，不能把该倍率与跨请求倍率相乘。

## 8. 本地检查

```bash
python -m pytest tests/test_saver -q
python -m compileall -q src experiments tests/test_saver
git diff --check
```

正式运行的进一步证据语义见[基准证据](benchmark-evidence.md)，场景定义见[业务负载](business-workloads.md)。
