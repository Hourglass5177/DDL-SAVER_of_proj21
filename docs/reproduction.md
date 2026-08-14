# 复现

## 环境与锁定补丁

原生性能只在 Linux/CUDA 环境运行。安装仓库依赖、vLLM 0.23.0 和本地模型快照：

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-inference.txt
```

从 vLLM 0.23.0 源码根目录应用仓库内的窄补丁后安装该源码：

```bash
git apply /path/to/proj21/patches/vllm/v0.23.0-gpu-apc-hook.patch
python -m pip install -e .
```

`native_runner` 加载 `SAVEROffloadingConnector`。默认 `--prefix-closure-mode off` 时，`lru` 与
`chain` 不注册 GPU hook；`regret2` 仅在 `expected_kv_groups == 1` 时注册有界 admission/victim hook。
显式 `--prefix-closure-mode shadow` 会为三种策略增加 adapter-only 生命周期观测，但不得启用 live
feedback 或改变动作；hybrid 模型的 victim 选择仍保持原生路径。三种模式都由 vLLM 拥有 allocator、
ref count 和物理 load/store。

首次进入环境记录 GPU/driver/CUDA、CPU/cgroup、RAM、SSD、依赖和模型身份。每个结果由 runner 记录
commit/dirty、核心环境、完整 argv、run contract 和工件路径。

## 冻结 Regret2 长 trace

物化 480 请求显式点；它不属于默认 `--point all`：

```bash
python -m experiments.workload_generation \
  --point regret2-long-480 \
  --format canonical \
  --model-path /path/to/Qwen3-4B \
  --request-rate 3 \
  --output-dir /path/to/bundle
```

先运行 LRU：

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/Qwen3-4B \
  --trace /path/to/bundle/regret2-long-480/requests.jsonl \
  --manifest /path/to/bundle/regret2-long-480/manifest.json \
  --output-dir /path/to/runs/lru \
  --policy lru \
  --gpu-blocks 160 \
  --cpu-gb 0.2109375 \
  --ssd-gb 0.24610626697540283 \
  --request-rate 3 \
  --max-model-len 2048 \
  --ssd-last-copy-admission \
  --server-arg=--kv-cache-dtype=fp8 \
  --server-arg=--attention-backend=TRITON_ATTN
```

在锁定的 vLLM 0.23.0 + Triton + CPU/SSD KV transfer 组合下，`fp8_per_token_head` 已由原生运行证实会静默破坏外部恢复输出；标准 `fp8` 已通过 544-request output qualification。该结论不外推到其他 vLLM 版本。

复制同一命令运行候选，只改以下参数：

```bash
--output-dir /path/to/runs/regret2
--policy regret2
--reference-result /path/to/runs/lru
--output-probe-source any_external
```

第三专家评估必须显式指定模式，并保持其他参数不变：

```bash
# 可信反馈报告，不改变两专家动作
--expected-recovery-mode shadow

# 生产热路径候选；默认仍为 off
--expected-recovery-mode online
```

完整前缀价值第一阶段只能以 shadow 运行：

```bash
--prefix-closure-mode shadow
```

结果的 `saver.prefix_closure_shadow` 必须同时报告 available candidates、position/generic censor、commit
failure 与 selected/applied mismatch。该开关当前只验证特征覆盖和动作等价，不能作为三专家收益计入指标。
任何 request/residency/deferred metadata overflow 都必须 fail-closed；不能把 unavailable successor value
当作零外部性。

`shadow` 的 `result.json` 会包含 `expected_recovery_shadow` 与对应工件路径。报告至少检查 paired coverage、
censor rate、strict-new 数量、`loss_by_expert` 和 gate；仅有动作分歧不能证明在线收益。`online` 必须与同提交
`off` 成对比较 physical、CPU/SSD 来源、goodput、mean/P95 TTFT 和实际 ERC 选择次数。

`--promotion-destructive-threshold-blocks` 是默认 `0` 的危险实验开关，不属于正式复现参数；当前实现即使启用
也不再按请求大小阈值决策。不要在正式候选中开启。

需要历史对照时使用同边界 `--policy chain`，但 chain 不是当前候选。`--ssd-last-copy-admission` 必须在
所有 A/B 侧显式一致；不能把确定性放置收益归因给 Regret2。正式比较还必须共用模型、trace、arrival、
GPU blocks、CPU/SSD 容量、block size、输出长度与服务参数。

合格 run 必须请求全部成功，代表性恢复边界与同服务 GPU reference 输出一致，physical/tier 资格有效；
正命中必须有完整 payload 并实际完成 GPU load。策略事件、catalog、文件和 API counter 不算命中。

每个输出目录至少包含：

- `result.json`：环境、argv、run contract、吞吐/延迟和汇总资格；
- `requests.jsonl`：逐请求结果；
- `events/`：connector 原始物理事件；
- `server.log`：服务日志；
- 使用输出探针时的 `output-probe.json`。

## 其他场景

默认 native suite 仍用同一物化与运行链：

```bash
python -m experiments.workload_generation \
  --point tier-growing-recall --format canonical \
  --model-path /path/to/Qwen3-4B --request-rate 3 \
  --output-dir /path/to/workload
```

`tier-growing-recall` 固定 GPU/CPU/SSD=`160/192/224` blocks 与 `--max-model-len 2048`；普通点
manifest 的 `design_capacity_blocks` 只是场景描述，正式资源以 argv、run contract 和原生
`cache_geometry` 为准。旧 bundle 缺少 parent completion、phase barrier 或 root block 隔离时必须重物化。

active-KV 固定点、真实 LoRA 模型切换和比赛边界编排的完整命令见
[实验指南](../experiments/EXPERIMENT_GUIDE.md)。active-KV 的 GPU oracle 只用于同边界输出正确性，
不作性能 baseline；其结果称为“单请求最高有效上下文扩展倍数”，不能与跨请求可复用工作集的
“有效上下文扩展倍数”或策略命中收益相乘。

`experiments.run_competition_metrics capacity --capacity-comparison regret2_experts` 在共同 last-copy
数据面下编排 LRU、二专家 Regret2 和三专家 Regret2；默认 `legacy_pairwise` 保留历史整套数据面比较。
容量、吞吐边界、heldout 和扩展 trace 只有
[当前状态](current-status.md)书面 Go 后才能运行。

## Release 检查

只在最终候选、合并检查点或对外结论运行：

```bash
python -m pytest tests/test_saver -q
python -m compileall -q src experiments tests/test_saver
git diff --check
```
