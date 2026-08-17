# 复现

正式链路固定为：注册 workload → business matrix driver → registry arm → common native profile →
vLLM/SAVER → raw scorecard。运行前准备 Linux/CUDA、锁定的 vLLM 0.23.0、本地模型快照和仓库补丁。
正式系统只有 `saver`、`lmcache`、`native`、`vllm_apc`；SAVER 内部固定为
`LRU + reuse_prefix` 双专家 Regret2。旧第三专家、offline replay、competition runner 不进入矩阵。

## RTX 5090D / Blackwell 环境

当前 5090D 镜像的 PyTorch 使用 CUDA 13，而系统默认 `nvcc` 仍是 CUDA 12.8。FlashInfer 0.6.12
会用实际找到的 `nvcc` 决定 SM120 JIT 架构；CUDA 12.8 会使目标架构为空并在 warmup 失败。该镜像的
conda 环境已经包含 CUDA 13.2 compiler，运行原生 benchmark 时应显式选择它：

```bash
export CUDA_HOME=/root/miniconda3/envs/proj21-vllm/lib/python3.12/site-packages/nvidia/cu13
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0
```

正式 LMCache 0.4.7 local-disk 对照应用仓库内的透明最小补丁：它阻止 resident key 重复异步覆盖
同一路径，并在容量拒绝时清除 put-task。该补丁修复已在正式压力 trace 中复现的淘汰/写入竞态，
不改变 LMCache 的 LRU、容量、chunk size 或命中语义：

```bash
cd "$CONDA_PREFIX/lib/python3.12/site-packages"
git apply /path/to/proj21/patches/lmcache/v0.4.7-local-disk-race.patch
```

这里关闭的只是 FlashInfer top-k/top-p sampler；attention 仍使用 vLLM 选择的 FlashAttention。
启动前可用 `nvcc --version` 确认当前 compiler 为 CUDA 13.2。不要只设置 sampler 开关而继续使用
系统 CUDA 12.8，因为其他 FlashInfer JIT 入口仍需要正确的 SM120 compiler。

## 物化 workload

生成器的参数来自注册轴，`160` 只作 smoke，`800` 及以上才可报告：

```bash
python -m experiments.workload_generation \
  --catalog all \
  --model-path /path/to/model \
  --tier-profile tier-b16-g160-c192-s224 \
  --context-limit 8192 \
  --trace-request-count 800 \
  --pressure-intensity 1 \
  --format canonical \
  --output-dir /path/to/workloads
```

物化结果包含 `requests.jsonl`、`manifest.json`、`events.jsonl`；事件由注册 compiler 的 iterator 生成，
不以分析标签替换 data plane。正式矩阵 driver 为每个场景生成一条内嵌 progressive capacity windows 的
长 trace，不依赖调用方手工修改的 trace。

## 正式 8+2 business matrix

先确认源码树干净，结果根目录放在仓库外；driver 会拒绝脏树、仓库内 output root 和不完整的恢复状态。
先规划而不启动 server：

```bash
python -m experiments.run_business_benchmark \
  --model-path /path/to/model \
  --output-root /path/to/business-matrix \
  --tier-profile tier-b16-g160-c192-s224 \
  --context-limit 8192 \
  --trace-request-count 800 \
  --pressure-intensity 1 \
  --logical-block-bytes 2359296 \
  --plan-only
```

执行完整矩阵：

```bash
python -m experiments.run_business_benchmark \
  --model-path /path/to/model \
  --output-root /path/to/business-matrix \
  --tier-profile tier-b16-g160-c192-s224 \
  --context-limit 8192 \
  --trace-request-count 800 \
  --pressure-intensity 1 \
  --logical-block-bytes 2359296
```

`--catalog`、`--arm` 可重复选择注册子集；省略时分别为完整 8+2 与
`saver`、`lmcache`、`native`、`vllm_apc`，运行顺序也固定如此。
`--max-runs` 只限制本次执行量，不能把不完整矩阵当作 scorecard。正式 scorecard 要求
四系统和全部 8+2 场景，且 `--trace-request-count >= 800`。

相同场景只允许系统 arm 改变。完整参数来自 registry，不能通过命令行改 policy、专家、recovery、GPU/CPU/SSD
容量或任意 server argument。`native_runner --help` 的实际单点命令为：

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/model \
  --trace /path/to/bundle/requests.jsonl \
  --manifest /path/to/bundle/manifest.json \
  --events /path/to/bundle/events.jsonl \
  --output-dir /path/to/run/saver \
  --arm saver \
  --logical-block-bytes 2359296
```

其他系统只修改 `--arm`。每个系统用自己的同 prompt reference probe 做输出资格，不依赖执行顺序。
vLLM 0.23.0 默认开启 prefix caching，因此 `native` arm 会显式传入关闭选项；`vllm_apc`、
`lmcache` 与 `saver` 则显式开启，不能用“省略参数”表达 native GPU-only 基线。
服务名、host、port、GPU 利用率和启动超时只能使用 `native_runner --help` 中列出的 common profile 参数。

## 证据与恢复检查

每个 native result 至少应有：

- `result.json`：common profile、arm、请求汇总和 score 指标；
- `inputs/requests.jsonl`、`inputs/manifest.json`、`inputs/events.jsonl`：实际执行的输入 bytes；
- `requests.jsonl`：逐请求完成结果；
- `resource-samples.jsonl`：必需的原始资源采样；
- `events/`：全部 request terminal、`native_run_quiescent` 且 active/transfer/tier pending/primary inflight/
  promotion 全为零后冻结的 formal event namespace；
- `server.log`：server 关闭后的最终日志；
- 可选的 `output-probe.json` 与 `output-isolation.json`。

runner 先等待每个 formal request 的 terminal event，再等待 `native_run_quiescent` 的五项计数归零，之后才复制
`events/`；probe 只能写入隔离的 `runtime-events-after-formal-cut`，不能污染 formal 指标。`process_start` 必须
覆盖 scheduler 与每个 worker rank，记录实际 Python、SAVER metrics/spec/manager/policy 及 vLLM
scheduler/worker module path、role、rank、world size 与 PID。git commit/dirty、完整 argv、server/KV 配置、
环境和工件位置直接写入结果，不生成额外内容标识或摘要。worker world size 从 run profile 传给 reducer。最后一个
request 后如仍有 connector 后台工作，patched vLLM 会继续零请求 drain step；最后一个
completion 即使直接令现有计数归零，也由 one-shot latch 强制执行一次完整 manager drain，
不会提前结束 scheduler。scorecard 从输入 requests、输出 `requests.jsonl`、events 和
`resource-samples.jsonl` 重算 throughput、physical、外部 KV latency 与 resources，不接受手工编辑的汇总数字。

矩阵恢复直接核对 plan、scenario/point/arm、profile、结果状态和必需 raw artifacts。不要覆盖结果目录或只复制
`result.json`。

## active-KV +1 赛道

跨请求有效上下文扩展倍数使用每个 progressive window 的 `reusable WSS × continuous physical prefix
reuse rate`，取最大值并相对同场景 GPU-only `vllm_apc` 归一化。服务质量门槛形成独立的
`service_qualified_capacity`；两者不得混用。

active-KV 是独立的单请求赛道，不是 8+2 的第 11 个场景。它使用独立 workload、容量/输出 oracle 和资格
记录；不能把 active-KV 的上下文倍数、额外 GPU scratch 或输出结果乘入 business matrix，也不能把它归因于
Regret2。该指标相对 native GPU-only 单请求容量；当前已闭合下界为 `287/159 = 1.805031x`。
本 business runner 的 common profile 固定 `active_kv_streaming=false`；
active-KV 复现应沿其专用注册入口执行。

## 本地检查

```bash
python -m src.runtime.native_runner --help
python -m experiments.run_business_benchmark --help
python -m pytest tests/test_saver -q
python -m compileall -q src experiments tests/test_saver
git diff --check
```
