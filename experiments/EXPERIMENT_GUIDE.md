# 原生实验入口

仓库只保留一条正式运行链：canonical workload → `native_runner` → vLLM → SAVER。
LRU与chain必须使用同一模型、trace、arrival、GPU blocks、CPU/SSD容量和服务参数。

## 1. 物化workload

```bash
python -m experiments.workload_generation \
  --point conversation-growing-recall \
  --format canonical \
  --model-path /path/to/Qwen3-4B \
  --request-rate 3 \
  --output-dir tmp/workloads
```

输出目录包含 canonical v2 `requests.jsonl`与`manifest.json`。同一 phase 内按固定 offset 发请求；phase 之间有
完成 barrier。只有显式传入`--request-rate`时才等比例改变 phase 内 arrival。

当前 suite 可用 `--list` 查看，共十三个互补点。`tier-growing-recall` 依次进入 nominal GPU、CPU、SSD
压力区间，并在 manifest 中记录边界和阶段累计工作集；正式tier资格仍要求真实geometry、CPU/SSD store
和CPU→SSD store path，具体复用source只作诊断。
相同 prefix 的行为仅由低压 guardrail 覆盖。独立 root 的首个完整 token block 必须不同；物化器
发现跨 root 完整块 LCP 时拒绝输出。

| point | 设计语义 |
|---|---|
| `tier-growing-recall` | 48请求/42 parent edge；Qwen3-4B tokenizer下`gpu-fit→cpu-spill→cpu-recall→ssd-spill→recall`累计完整块为137→335→352→508→557，评分`cpu-recall+recall`，跨越160/192/224-block GPU/CPU/CPU/SSD/SSD配置 |
| `conversation-growing-recall` | 两个会话交错增长，暂停运行干扰会话，再从原 parent 继续 |
| `agent-branching-recall` | 共享计划分成 search/deploy，经历失败、工具噪声后分别 retry |
| `low-stable-long-prefix` | 唯一相同 prefix 重复点，12 次低压访问用于回退 guardrail |
| `hot-cold-scan` | 两个热点会话持续增长，与 24 个 one-shot 冷 prefix 按固定 seed 随机混排 |
| `gradual-drift` | 四个增长会话按 old:new 的 6:2→4:4→2:6→1:7→6:2 渐进迁移并恢复旧热点 |
| `high-stable-hot-cold` | 两个固定长热点与 16 个 one-shot 冷 prefix 交替，验证高压稳定热点保护 |
| `rag-long-doc` | 两个稳定长文档经过一轮检索文档扫描后再次复用 |
| `multi-tenant-abrupt-recall` | 等长 A/B→C/D→A/B 校准点，用于隔离突发租户切换 |
| `agent-model-switch` | 单个 agent 在基础模型与真实 LoRA 路由间切换并分别 recall |
| `request-preemption-stress` | 8 个活跃对话同时续写，不同上下文成本下有多个 victim 能单次覆盖缺口 |
| `rag-preemption-burst` | 6 个已缓存长文档同时做 384/512-token 摘要，比较多个大 victim |
| `agent-preemption-burst` | 10 个独立 agent 任务进入 256–768-token 规划洪峰，缺口大于任一 victim |

parent/depends-on edge 等待父请求终态；同 phase 无依赖请求保持并发。每个点都把测量阶段的显式
target 输出与同一 server 内串行生成的 salted GPU reference 比较；target 的物理来源只取测量阶段
已经完成的请求，不能由探针再次访问改写。普通点要求 GPU-local，tier 点的输出资格接受任一真实
GPU-local或CPU/SSD恢复复用，SSD压力由独立tier qualification证明；capacity按当前书面Go解析目标来源。探针不进入
measured 吞吐、物理 prefix、fallback、tier store 或资源统计。`result.json`中的真实 cache geometry
必须与 tier manifest 一致。

非 tier 点的`design_capacity_blocks`只记录场景设计值，manifest 明确标为`descriptive_only`；它不
冒充 runner 已执行的 GPU 或三级总容量。正式固定点必须在`current-status`写明实际 geometry，并由
LRU/chain run contract 保持一致。tier 点的 160/192/224 split 才由 runner 原生强制核对。
运行 tier 点时同时固定`--max-model-len 2048`；runner 会在启动前检查服务上限既能容纳最长请求，
又不超过`gpu_blocks × block_tokens`。

## 2. LRU基线

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/Qwen3-4B \
  --trace tmp/workloads/conversation-growing-recall/requests.jsonl \
  --output-dir tmp/native/lru \
  --policy lru \
  --gpu-blocks 727 \
  --cpu-gb 1 \
  --ssd-gb 2
```

## 3. chain候选

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/Qwen3-4B \
  --trace tmp/workloads/conversation-growing-recall/requests.jsonl \
  --output-dir tmp/native/chain \
  --policy chain \
  --reference-result tmp/native/lru \
  --gpu-blocks 727 \
  --cpu-gb 1 \
  --ssd-gb 2
```

`--reference-result`只接受 trace、arrival rate、模型和全部资源参数一致的 run contract，然后把
跨 server 文本差异记录为诊断，不改写请求成功或 goodput。同一 server 的恢复探针才负责 measured
target 与 GPU reference 的正确性资格。`result.json`保存commit/dirty、环境、完整argv、吞吐、
输出资格和物理连续prefix；`requests.jsonl`保存逐请求结果；`events/`保存connector原始事件；
`server.log`保存服务输出。runner只终止自己启动的独立进程组。

旧实验矩阵和双runner入口已删除。需要新固定点时扩展canonical workload IR，不再新增另一套runner。

### 请求抢占压力点

三个抢占点必须使用各自固定的并发几何，避免退化成“不抢占”、
“只有一个可行 victim”或“单请求饥饿”：

| point | request rate | GPU blocks | 预期选择形态 |
|---|---:|---:|---|
| `request-preemption-stress` | 16 | 520 | 多个 victim 可单次覆盖缺口 |
| `rag-preemption-burst` | 12 | 680 | 多个长 prompt victim 可选 |
| `agent-preemption-burst` | 20 | 560 | 无单一 victim 足够，需要连续决策 |

```bash
python -m experiments.workload_generation \
  --point request-preemption-stress --format canonical \
  --model-path /path/to/Qwen3-4B --request-rate 16 \
  --output-dir tmp/preemption-workload

python -m src.runtime.native_runner \
  --model-path /path/to/Qwen3-4B \
  --trace tmp/preemption-workload/request-preemption-stress/requests.jsonl \
  --output-dir tmp/native/preemption-native \
  --policy lru --request-preemption-policy native \
  --request-rate 16 --gpu-blocks 520 --max-model-len 4096 \
  --cpu-gb 0.003 --ssd-gb 0
```

对 `min_recompute` 复用同一 bundle 和全部资源参数，只改
`--request-preemption-policy min_recompute`，并用 native 结果目录作 `--reference-result`。
`0.003 GiB` CPU 只用于满足当前 offloading connector 至少一个 KV block 的启动约束；
该固定点不用 CPU/SSD 容量缓解 GPU 压力。

## 4. 比赛边界与汇总

`run_competition_metrics`只编排上述`native_runner`，不实现另一条数据路径。单点A/B：

```bash
python -m experiments.run_competition_metrics ab \
  --model-path /path/to/Qwen3-4B \
  --trace tmp/workloads/conversation-growing-recall/requests.jsonl \
  --output-dir tmp/competition/fixed \
  --request-rate 3 --gpu-blocks 727
```

`throughput`为每个 chain rate 使用相同 rate 的 LRU reference，并按包含客户端排队/dispatch lag
的TTFT/E2E SLO搜索可持续RPS。`capacity`当前默认冻结；只有每个bundle声明
`saver.capacity-single-variable.v1`且共享同一 invariant ID 时才允许运行。其`--trace`可使用
`{value}`占位符。两项完成后用
`scorecard`合并`competition.json`、`capacity.json`和`throughput.json`，得到有效上下文扩展倍数与
可持续RPS倍数。未确认的边界不会发布倍数。边界搜索只运行LRU与chain；每次原生执行仍保存完整的
`result.json`与请求明细。

容量 family 只改变 12 个 root 的 block 数；请求数固定为 60，五个 phase 的访问顺序和 arrival
不变。family 值表示 12 个 root 的唯一 blocks 总数：

```bash
python -m experiments.workload_generation \
  --capacity-blocks 960 --capacity-blocks 1200 \
  --format canonical --model-path /path/to/Qwen3-4B \
  --request-rate 3 --output-dir tmp/capacity-workloads
```

已闭合且输入边界未变的 LRU 固定点可通过 `ab --lru-dir /path/to/lru` 只读继承。容量与吞吐搜索
必须等待 `docs/current-status.md` 的单独书面 Go；当前 GPU second-touch admission 已在 Fast 停止。

`agent-model-switch`原生运行必须给`model-b`配置与 Qwen3-4B 兼容的真实 LoRA：

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/Qwen3-4B \
  --trace tmp/workloads/agent-model-switch/requests.jsonl \
  --policy chain --output-dir tmp/native/model-switch \
  --model-route model-b=model-b \
  --server-arg=--enable-lora \
  --server-arg=--lora-modules \
  --server-arg=model-b=/path/to/compatible-lora
```
