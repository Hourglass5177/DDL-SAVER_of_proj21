# 复现说明

## 1. 当前阶段

当前版本提供轻量级三级KV Cache模拟器、WSL2环境冻结记录，以及Qwen3-0.6B普通vLLM推理smoke入口。模型权重、数据集、原始日志和大型实验结果不提交到Git仓库。

## 2. 环境要求

- Linux或WSL Ubuntu
- Bash
- Python 3.8及以上版本

模拟器仅依赖Python标准库。仓库根目录`requirements.txt`保存通用测试和数据分析依赖，`requirements-inference.txt`记录真实推理基线使用的vLLM与LMCache版本。完整版本矩阵见[progress/004-version-freeze.md](progress/004-version-freeze.md)。

真实推理环境按以下顺序安装，避免普通开发环境被迫安装CUDA依赖，也避免pip提前选择错误的PyTorch版本：

```bash
conda create -n proj21-vllm python=3.12 -y
conda activate proj21-vllm
conda install -c conda-forge cmake ninja -y

python -m pip install -U pip uv
uv pip install vllm==0.23.0 --torch-backend=auto
uv pip install lmcache==0.4.7
uv pip install -r requirements.txt
```

## 3. 运行基线

```bash
./scripts/run_baseline.sh
```

也可以自定义模拟器参数：

```bash
./scripts/run_simulator.sh \
  --gpu-blocks 4 \
  --cpu-blocks 8 \
  --storage-blocks 16 \
  --steps 32 \
  --working-set 12
```

## 4. 实验配置

示例配置见[../experiments/configs/baseline.example.yaml](../experiments/configs/baseline.example.yaml)。当前脚本尚未解析YAML配置，该文件用于约定后续实验配置结构。

## 5. 数据管理

模型权重、数据集、运行日志、访问轨迹和大型实验结果不得提交到Git仓库。`experiments/traces/`和`experiments/results/`仅保留目录占位文件。

## 6. Qwen3-0.6B普通vLLM推理

在WSL2中进入项目目录并激活环境：

```bash
conda activate proj21-vllm
```

首次运行会从HuggingFace缓存或下载`Qwen/Qwen3-0.6B`权重。当前WSL2本机验证使用保守参数：

```bash
./scripts/run_qwen_vllm_smoke.sh \
  --max-model-len 512 \
  --max-tokens 8 \
  --gpu-memory-utilization 0.55 \
  --enforce-eager \
  --disable-async-scheduling
```

脚本会默认设置`VLLM_HOST_IP=127.0.0.1`、`GLOO_SOCKET_IFNAME=lo`和`NCCL_SOCKET_IFNAME=lo`，避免vLLM在WSL2中选到代理/TUN网卡地址。WSL2下vLLM0.23.0会误判UVA不可用，脚本在当前Python进程内启用workaround；正式实验需要在原生Ubuntu或实验室Linux机器上复验。

验证记录见[progress/005-qwen-vllm-smoke.md](progress/005-qwen-vllm-smoke.md)。

## 7. vLLM Automatic Prefix Caching最小实验

APC用于复用多个请求完全相同前缀对应的KVcache，主要优化prefill阶段。当前使用两个共享长前缀的tokenized prompts验证vLLM本地prefixcache命中。

开启APC：

```bash
./scripts/run_qwen_vllm_apc_smoke.sh \
  --shared-prefix-tokens 1536 \
  --max-model-len 2048 \
  --max-tokens 1 \
  --gpu-memory-utilization 0.55 \
  --enforce-eager \
  --disable-async-scheduling \
  --enable-log-stats
```

关闭APC对照：

```bash
./scripts/run_qwen_vllm_apc_smoke.sh \
  --shared-prefix-tokens 1536 \
  --max-model-len 2048 \
  --max-tokens 1 \
  --gpu-memory-utilization 0.55 \
  --enforce-eager \
  --disable-async-scheduling \
  --enable-log-stats \
  --disable-prefix-caching
```

当前WSL2验证结果：开启APC时vLLM日志显示`Prefix cache hit rate: 49.5%`；关闭APC时显示`Prefix cache hit rate: 0.0%`。记录见[progress/006-vllm-apc-smoke.md](progress/006-vllm-apc-smoke.md)。
