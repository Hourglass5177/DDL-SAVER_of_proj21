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

`160` 请求只用于 smoke，`800` 及以上才可进入正式 scorecard。查看注册的 8+2 catalog：

```bash
python -m experiments.workload_generation --list
```

生成 canonical bundle：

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

bundle 包含 `requests.jsonl`、`manifest.json`、`events.jsonl`：分别是按全局 arrival offset 排序的请求、
注册轴与窗口/score IDs、同一请求和 tokenizer 生成的输入事件。正式 driver 会按同一注册定义生成每个
场景的一条 progressive-capacity 长 trace，不需要手工修改这些文件。runner 稳定读取三份原始输入，
核对注册内容，并把实际执行的字节保存到结果目录的 `inputs/`。

## 5. 正式 8+2 矩阵

结果目录必须位于仓库外。探索运行可使用脏工作树，但结果必须记录 commit/dirty、环境、完整命令与
原始工件位置；正式发布的结果须绑定明确版本。先生成计划：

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
显式关闭 APC，vLLM APC 为 GPU-only 容量分母，LMCache 和 SAVER 使用各自的数据层。注册 arm 决定
backend/APC/策略配置；common native profile 记录公共 runtime 参数，不能用旧式自由策略参数改变比较轴。

## 6. 结果与断点恢复

每个合格 run 至少保留：

- `result.json`：完整 argv、commit/dirty、环境、arm、geometry 和汇总；
- `inputs/`：实际执行的三份 canonical 输入；
- `requests.jsonl`：逐请求结果；
- `resource-samples.jsonl`：原始资源采样；
- `events/`：formal 物理事件和最终 quiescent 事件；
- `server.log`：完整服务日志。

`common_execution_contract` v2 在 `result.json` 中记录模型、geometry、arrival、sampling 等公共设置，
并以 `inputs: "inputs/"` 指向同目录原始输入；不再把 trace、manifest、events 嵌入合同。reference 比较
同时支持旧 v1 合同中的嵌入输入和 v2 结果旁的 `inputs/`，旧工件无需改写。

所有正式请求先完成 terminal，SAVER 还需等到 `native_run_quiescent` 与后台任务清空，才把正式物理事件冻结
到 `events/` 并计算指标。之后的输出 probe 使用隔离事件目录，不能修改正式计分事件或分母。输出正确性
探针与同缓存边界的 GPU reference 比较；资源不足重算不产生物理命中。

scorecard 从注册输入和原始 `requests.jsonl` 重算成功数、吞吐及窗口指标；SAVER 的连续物理复用和
外部访问延迟由冻结的 `events/` 重算，其他 arm 使用各自真实的 API/backend 遥测；资源从
`resource-samples.jsonl` 重算。不采信 `result.json` 中现成的派生数字。
失败请求不贡献吞吐；没有外部物理访问时延迟为 N/A。恢复时复用完整 output root，核对 plan 的场景、
point、arm、profile、状态及必需原始工件；不要只复制 `result.json`，也不要覆盖不同配置的
`matrix-plan.json`。

跨请求有效上下文倍率取每个 progressive window 的 `reusable WSS × continuous physical prefix reuse
rate` 最大值，并相对同场景 GPU-only `vllm_apc` 的最大值归一化。服务合格容量是单独指标：连续
物理命中率至少 80%、吞吐至少为 APC 的 85%、mean TTFT 至多为 APC 的 150%。吞吐与命中只用
800 请求中注册的 560 个 score requests；mean TTFT 覆盖全部 800 个 formal requests，且不包含
dispatch lag。比较时另看 dispatch lag，避免客户端排队掩盖服务退化。

## 7. Active-KV 边界

active-KV 是独立单请求实验，不属于 8+2 business matrix。实现入口是 `native_runner --enable-streaming`，
但当前仓库没有把原容量搜索 trace 注册为一键矩阵，因此 `287/159 = 1.805×` 是已冻结实验结果，而不是
可由上述 8+2 命令重新推导的数值。复现新的 active-KV 容量结论时必须另行保存单请求 trace、native/SAVER
边界命令、输出 oracle 和完整原始结果，不能把该倍率与跨请求倍率相乘。

## 8. CLI 演示与离线结果查看

```bash
python -m experiments.demo_cli list
python -m experiments.demo_cli report --result /path/to/run
python -m experiments.demo_cli report --summary experiments/final-matrix-summary.json --catalog coding-repository-agent
```

`report --result` 接受 `result.json` 或其目录；`--summary` 读取冻结矩阵摘要，省略 `--catalog` 时逐场景显示。
这两个入口不加载模型、不使用 GPU；它们显示历史结果，不代表新运行或重新取得原生资格。无样本为 N/A，真实零值保留为 0。

`plan/run/cloud` 保留原有模型、输出目录和场景参数，`plan` 只显示配置与实际命令，`run/cloud` 调用正式运行器。
160 请求为 smoke，400 为候选观察，注册的 800 请求及以上才具有正式报告规模；运行结果仍须满足原有测量要求。

## 9. 本地检查

```bash
python -m pytest tests/test_saver -q
python -m compileall -q src experiments tests/test_saver
git diff --check
```

场景、窗口和四系统定义见[业务负载](business-workloads.md)；常见测量陷阱见
[原生测量注意事项](../experiments/BENCHMARK_PITFALLS.md)。
