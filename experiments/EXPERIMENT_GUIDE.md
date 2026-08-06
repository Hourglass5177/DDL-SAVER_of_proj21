# 原生实验入口

仓库只保留一条正式运行链：canonical workload → `native_runner` → vLLM → SAVER。
LRU与chain必须使用同一模型、trace、arrival、GPU blocks、CPU/SSD容量和服务参数。

## 1. 物化workload

```bash
python -m experiments.workload_generation \
  --point native-tier-weighted-recall \
  --format canonical \
  --model-path /path/to/Qwen3-4B \
  --request-rate 3 \
  --output-dir tmp/workloads
```

输出目录包含`requests.jsonl`与`manifest.json`。runner按记录的offset发请求；只有显式传入
`--request-rate`时才等比例改变arrival。

## 2. LRU基线

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/Qwen3-4B \
  --trace tmp/workloads/native-tier-weighted-recall/requests.jsonl \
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
  --trace tmp/workloads/native-tier-weighted-recall/requests.jsonl \
  --output-dir tmp/native/chain \
  --policy chain \
  --reference-result tmp/native/lru \
  --gpu-blocks 727 \
  --cpu-gb 1 \
  --ssd-gb 2
```

`--reference-result`逐请求直接比较生成文本。`result.json`保存commit/dirty、环境、完整argv、
吞吐、输出比较和物理连续prefix；`requests.jsonl`保存逐请求结果；`events/`保存connector原始事件；
`server.log`保存服务输出。runner只终止自己启动的独立进程组。

旧实验矩阵和双runner入口已删除。需要新固定点时扩展canonical workload IR，不再新增另一套runner。

## 4. 比赛边界与汇总

`run_competition_metrics`只编排上述`native_runner`，不实现另一条数据路径。单点A/B：

```bash
python -m experiments.run_competition_metrics ab \
  --model-path /path/to/Qwen3-4B \
  --trace tmp/workloads/native-tier-weighted-recall/requests.jsonl \
  --output-dir tmp/competition/fixed \
  --request-rate 3 --gpu-blocks 727
```

`throughput`按TTFT/E2E SLO搜索可持续RPS。`capacity`按整数working-set搜索可复用容量边界，
其`--trace`可使用`{value}`占位符指向预先由canonical IR物化的不同容量bundle。两项完成后用
`scorecard`合并`competition.json`、`capacity.json`和`throughput.json`，得到有效上下文扩展倍数与
可持续RPS倍数。边界搜索只运行LRU与chain；每次原生执行仍保存完整的`result.json`与请求明细。

容量 family 的值表示所有 learn/shift 前缀的唯一 blocks 总数，每条前缀固定 240 blocks：

```bash
python -m experiments.workload_generation \
  --capacity-blocks 960 --capacity-blocks 1200 \
  --format canonical --model-path /path/to/Qwen3-4B \
  --request-rate 3 --output-dir tmp/capacity-workloads
```

已闭合且输入边界未变的 LRU 固定点可通过 `ab --lru-dir /path/to/lru` 只读继承。容量与吞吐搜索
必须等待 `docs/current-status.md` 的单独书面 Go；当前 GPU second-touch admission 已在 Fast 停止。
