# 原生实验指南

仓库只有一条正式运行链：canonical workload → `native_runner` → vLLM → SAVER。所有 policy A/B
必须使用同一模型、trace、arrival、GPU blocks、CPU/SSD 容量、block size 和服务参数。

## 1. Workload 物化与覆盖

```bash
python -m experiments.workload_generation --list
python -m experiments.workload_generation \
  --point tier-growing-recall --format canonical \
  --model-path /path/to/Qwen3-4B --request-rate 3 \
  --output-dir tmp/workloads
```

`--list` 共列出 22 个点。默认 `--point all` 只物化下面 10 个 native 场景；5 个 active-KV 点和
7 个 Regret2 点必须显式选择。

| 默认点 | 设计语义 |
|---|---|
| `tier-growing-recall` | 48 请求增长链，依次跨越 GPU、CPU 与 SSD 压力并回访 |
| `conversation-growing-recall` | 两个会话交错增长、暂停后从原 parent 继续 |
| `agent-branching-recall` | 共享计划分支，经失败与工具噪声后 retry |
| `low-stable-long-prefix` | 低压固定长 prefix 回退 guardrail |
| `hot-cold-scan` | 增长热点与 one-shot 冷扫描交错 |
| `gradual-drift` | 多会话热点比例渐进迁移并回归 |
| `high-stable-hot-cold` | 固定长热点在高压冷流量中保持 |
| `rag-long-doc` | 长文档检索扫描后再次复用 |
| `multi-tenant-abrupt-recall` | A/B→C/D→A/B 突发切换校准 |
| `agent-model-switch` | 基础模型与真实 LoRA 分别 recall |

显式点为 `active-kv-long`、`active-kv-boundary`、`active-kv-capacity`、`active-kv-shared-branch`、
`active-kv-tier-growing`，以及 `regret2-mechanism-16`、`regret2-smoke-64`、`regret2-long-480`、
`regret2-scan-drift-480`、`regret2-branch-tier-480`、`regret2-stable-rag-480`、`regret2-extension-800`。
小点用于机制与退化检查；三个新增 480 请求点覆盖 scan/drift、branch/tier 和 stable/RAG 长期适应语义。

输出是 canonical v2 `requests.jsonl` 与 `manifest.json`。parent/depends-on edge 等待父请求终态；同 phase
无依赖请求保持并发；phase 之间有完成 barrier。物化器使用目标 tokenizer 核对增长 edge 的完整块 LCP，
并隔离独立 root 的首个完整块。

普通点的 `design_capacity_blocks` 只是描述。正式资源以完整 argv、run contract 和原生
`cache_geometry` 为准；`tier-growing-recall` 的 GPU/CPU/SSD=`160/192/224` split 由 runner 强制核对。

## 2. 原生 LRU、chain 与 Regret2

LRU 基线示例：

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/Qwen3-4B \
  --trace tmp/workloads/tier-growing-recall/requests.jsonl \
  --manifest tmp/workloads/tier-growing-recall/manifest.json \
  --output-dir tmp/native/lru --policy lru \
  --gpu-blocks 160 --cpu-gb 0.217529296875 \
  --ssd-gb 0.25379669666290283 --request-rate 3 \
  --max-model-len 2048 --ssd-last-copy-admission \
  --server-arg=--kv-cache-dtype=fp8 \
  --server-arg=--attention-backend=TRITON_ATTN
```

在锁定的 vLLM 0.23.0 + Triton + CPU/SSD KV transfer 组合下，`fp8_per_token_head` 已由原生运行证实会静默破坏外部恢复输出；标准 `fp8` 已通过 544-request output qualification。该结论不外推到其他 vLLM 版本。

同边界候选只改变 policy、output 和 reference：

```bash
--policy regret2
--output-dir tmp/native/regret2
--reference-result tmp/native/lru
```

`chain` 用法相同，但它是冻结的历史对照。`lru`/`chain` 不注册 GPU hook；`regret2` 仅在单 KV-group
模式启用窄 hook。`--ssd-last-copy-admission` 必须在 A/B 两侧一致，不能作为候选隐式变量。

正式长 trace 使用：

```bash
python -m experiments.workload_generation \
  --point regret2-long-480 --format canonical \
  --model-path /path/to/Qwen3-4B --request-rate 3 \
  --output-dir tmp/regret2-bundle
```

然后用上面的 `160/192/224` geometry、3 RPS、`--max-model-len 2048`、FP8/Triton 和 last-copy 分别运行
LRU 与 Regret2；候选增加 `--output-probe-source any_external`。正式参数和资格见
[`docs/reproduction.md`](../docs/reproduction.md)，是否允许新 run 只看
[`docs/current-status.md`](../docs/current-status.md)。

`--reference-result` 核对 trace、arrival、模型和资源合同；跨 server 文本差异只作诊断。同一 server、
同 cached boundary 的 GPU reference 探针才负责输出资格。`result.json` 保存环境、argv、吞吐、延迟和
物理连续 prefix；`requests.jsonl`、`events/` 与 `server.log` 保留逐请求及数据面证据。

## 3. Active-KV 与模型切换

active-KV capacity 先生成 `active-kv-capacity`，再用 GPU288 LRU 生成同边界输出 oracle，最后在 GPU160
运行 `--active-kv-streaming --active-kv-scratch-blocks 64` 候选。两侧模型、trace、CPU/SSD 和采样必须相同；
oracle 不是性能 baseline，额外 GPU 页不计入候选资源。合格结果要求 3/3、target 与 oracle 一致、
active source 为 192 blocks 且 physical 有效。

`agent-model-switch` 的 `model-b` 必须是真实兼容 LoRA：

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/Qwen3-4B \
  --trace tmp/workloads/agent-model-switch/requests.jsonl \
  --policy lru --output-dir tmp/native/model-switch \
  --model-route model-b=model-b \
  --server-arg=--enable-lora \
  --server-arg=--lora-modules \
  --server-arg=model-b=/path/to/compatible-lora
```

不能用两个别名伪造模型切换。当前多模型没有正式 Regret2 资格，命令只说明路由合同。

## 4. 比赛边界与汇总

`experiments.run_competition_metrics` 只编排同一 `native_runner`。其 `ab`、`throughput` 和 `capacity`
当前固定为 LRU/chain，不支持原生 Regret2 候选；`regret2` 子命令是离线事件 replay，不替代
`native_runner --policy regret2` 的 GPU/CPU/SSD 实测。

```bash
python -m experiments.run_competition_metrics ab \
  --model-path /path/to/Qwen3-4B \
  --trace tmp/workloads/conversation-growing-recall/requests.jsonl \
  --output-dir tmp/competition/fixed \
  --request-rate 3 --gpu-blocks 727
```

`throughput` 按同 rate 的 LRU reference 和包含 dispatch lag 的 TTFT/E2E SLO 搜索可持续 RPS。
`capacity` 只有 bundle 声明同一 single-variable contract 才可运行。两者都必须先获得状态页书面 Go；
没有确认的边界不得发布倍率。已闭合且输入未变的 LRU 固定点可以只读继承，不重复重型实验。

## 5. 判读底线

- 请求必须成功，代表性恢复输出必须与同边界 GPU reference 一致。
- 正命中必须有完整 payload 并真实完成 GPU load；catalog、文件、APC counter 和策略事件不算命中。
- continuous physical prefix 在首个缺口停止；scatter hit 单列。无物理样本为 N/A。
- 失败请求不能制造吞吐或 goodput；同时查看 dispatch lag、TTFT/E2E、GPU/RSS 与进程 I/O。
- active-KV、last-copy、FP8 和在线学习各自归因，不相乘、不混写。
- runner 只终止自己登记的独立进程组。

常见 trace、指标和数据面误判见 [`BENCHMARK_PITFALLS.md`](BENCHMARK_PITFALLS.md)。
