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

当前 suite 可用 `--list` 查看，共六个互补点：tier 增长压力、conversation 暂停恢复、agent 分支、
低压稳定、冷热扫描和 gradual drift。`tier-growing-recall` 依次进入 nominal GPU、CPU、SSD
压力区间，并在 manifest 中记录边界和阶段累计工作集；正式 SSD 资格仍要求物理 store/load 事件。
相同 prefix 的行为仅由低压 guardrail 覆盖。独立 root 的首个完整 token block 必须不同；物化器
发现跨 root 完整块 LCP 时拒绝输出。

| point | 设计语义 |
|---|---|
| `tier-growing-recall` | 每阶段增长两条链，累计工作集按 128→320→464→528 blocks 跨越 GPU/CPU/SSD nominal 区间 |
| `conversation-growing-recall` | 两个会话交错增长，暂停运行干扰会话，再从原 parent 继续 |
| `agent-branching-recall` | 共享计划分成 search/deploy，经历失败、工具噪声后分别 retry |
| `low-stable-long-prefix` | 唯一相同 prefix 重复点，12 次低压访问用于回退 guardrail |
| `hot-cold-scan` | 两个热点会话持续增长，与 24 个 one-shot 冷 prefix 按固定 seed 随机混排 |
| `gradual-drift` | 四个增长会话按 old:new 的 6:2→4:4→2:6→1:7→6:2 渐进迁移并恢复旧热点 |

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

`--reference-result`只接受 trace digest、arrival rate、模型和全部资源参数一致的 run contract，
然后逐请求比较生成文本。`result.json`保存commit/dirty、环境、完整argv、
吞吐、输出比较和物理连续prefix；`requests.jsonl`保存逐请求结果；`events/`保存connector原始事件；
`server.log`保存服务输出。runner只终止自己启动的独立进程组。

旧实验矩阵和双runner入口已删除。需要新固定点时扩展canonical workload IR，不再新增另一套runner。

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

容量 family 的值表示所有 learn/shift 前缀的唯一 blocks 总数，每条前缀固定 240 blocks：

```bash
python -m experiments.workload_generation \
  --capacity-blocks 960 --capacity-blocks 1200 \
  --format canonical --model-path /path/to/Qwen3-4B \
  --request-rate 3 --output-dir tmp/capacity-workloads
```

已闭合且输入边界未变的 LRU 固定点可通过 `ab --lru-dir /path/to/lru` 只读继承。容量与吞吐搜索
必须等待 `docs/current-status.md` 的单独书面 Go；当前 GPU second-touch admission 已在 Fast 停止。
