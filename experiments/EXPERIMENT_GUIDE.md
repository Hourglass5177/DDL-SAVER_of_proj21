# 原生实验指南

仓库只有一条正式业务运行链：

```text
business_*.py 注册表 → canonical materialize → run_business_benchmark
→ native_runner → vLLM/SAVER → scenario scorecard
```

正式 arm 只有 `lru`、`regret2_two`。旧 `chain`、offline replay、competition runner 已废弃并从
活跃实现删除，历史只保留在 Git。

RTX 5090D 原生运行必须先按 [`docs/reproduction.md`](../docs/reproduction.md) 选择 conda 环境内的
CUDA 13.2 compiler；系统默认 CUDA 12.8 不能编译 FlashInfer 0.6.12 的 SM120 JIT。

## 1. 注册 workload 与矩阵

查看 8+2 catalog：

```bash
python -m experiments.workload_generation --list
```

生成一个可审计 bundle：

```bash
python -m experiments.workload_generation \
  --catalog all \
  --model-path /path/to/model \
  --tier-profile tier-b16-g160-c192-s224 \
  --context-limit 8192 \
  --trace-request-count 800 \
  --pressure-intensity 1 \
  --format canonical \
  --output-dir tmp/workloads
```

正式矩阵固定以下两臂：

| ID | 注册语义 |
|---|---|
| `lru` | Common last-copy LRU |
| `regret2_two` | 原始二专家 Regret2 |

容量轴由 tier profile 注册，两个 profile 各 10 点：

- `tier-b16-g160-c192-s224`：`144, 160, 176, 336, 352, 368, 560, 576, 592, 704`；
- `tier-b16-g512-c1024-s2048`：`480, 512, 544, 1472, 1536, 1600, 3456, 3584, 3712, 3840`。

`trace_request_count=160` 只用于 smoke，`400` 用于候选阶段观察在线学习且不进入正式结论；
`800/1600/2400/3000` 才可 report。完整 8+2 scorecard 还要求
所有场景、所有 10 点和两臂均完成。

## 2. 规划、运行与单点入口

正式矩阵 driver 的参数以实际 `--help` 为准。先做无 server 规划：

```bash
python -m experiments.run_business_benchmark \
  --model-path /path/to/model \
  --output-root /path/to/business-matrix \
  --tier-profile tier-b16-g160-c192-s224 \
  --context-limit 8192 \
  --trace-request-count 800 \
  --pressure-intensity 1 \
  --logical-block-bytes 1048576 \
  --plan-only
```

确认 plan 后去掉 `--plan-only` 执行。默认 `--catalog all` 和全部两臂；`--catalog`、`--arm` 可重复选择
注册子集。`--output-root` 必须在仓库外；driver 要求源码树干净，并把未完成 attempt 放在自有 scratch 中。
完整矩阵在一个固定 tier/轴组合执行 200 个 native run；`--logical-block-bytes` 必须换成实际校准值。
当前文档只定义复现入口和证据门槛，不代表矩阵已有性能结果。

单点 native runner 的真实参数是：

```bash
python -m src.runtime.native_runner \
  --model-path /path/to/model \
  --trace /path/to/bundle/requests.jsonl \
  --manifest /path/to/bundle/manifest.json \
  --events /path/to/bundle/events.jsonl \
  --output-dir /path/to/run/lru \
  --arm lru \
  --logical-block-bytes 1048576
```

runner 只从 `--arm` 查 registry，并从 manifest/模型/仓库/环境/SSD 构造 common profile。不存在自由
`--policy`、容量、request rate、server argument 或专家参数；候选只把 `--arm` 改为
`regret2_two`，矩阵 driver 负责先验证同点 LRU。

## 3. 五指标 scorecard

每个场景的每个容量点都输出同五个指标组：

1. 跨请求有效上下文容量：从最小点连续通过后，取边界点 tokenizer 实测的可复用完整 prefix blocks 及相对
   LRU 倍率；注册 working set 只是内容预算，不冒充增长链的真实物理工作集；
2. 连续物理 prefix reuse rate；
3. 总 token 吞吐；
4. 按物理 key block 加权的外部 KV 访问延迟；
5. 资源使用：CPU、RSS、进程 I/O、GPU memory、SSD footprint。

`runtime_qualification` 是必要门槛，不是平均分。scorecard 按场景保存 points 和容量边界，
禁止跨场景、跨 tier 或跨固定轴组合平均；无外部物理负载的延迟保留为合法 N/A。

## 4. 证据、probe 与 resume

runner 首次稳定读取三份输入 bytes，并将实际执行 bytes 写入 `inputs/`；代码重新生成的注册 trace、manifest
和 events 必须与这些 bytes 一致。formal 请求全部收到 terminal event 后，还必须出现
`native_run_quiescent`，并确认 active/transfer/tier pending/primary inflight/promotion 全为零，之后才稳定复制
runtime events 到 `events/`。此后才执行 output probe/isolation，probe 事件只在隔离 namespace 中存在。

`resource-samples.jsonl` 是必需的原始工件。`process_start` 记录实际 Python、SAVER repo/module、vLLM module
path、worker role/rank/world size 与 PID。scorecard 从输入 requests、输出 requests、formal events 和 resource
samples 重算 throughput、physical、外部 KV latency 与 resources。恢复时直接核对 scenario/point/arm、profile、
结果状态和必需工件；缺 result 或失败结果不能冒充完成状态。

## 5. active-KV +1

active-KV 是独立的单请求 +1 赛道，不进入 8+2 catalog 或 business scorecard。其 workload、输出 oracle、
scratch geometry 和资格应单独记录；不得把 active-KV 的上下文扩展或额外资源与两臂策略结果相乘。
business common profile 固定关闭 active-KV streaming。

## 6. 发布前本地检查

```bash
python -m src.runtime.native_runner --help
python -m experiments.run_business_benchmark --help
python -m pytest tests/test_saver -q
python -m compileall -q src experiments tests/test_saver
git diff --check
```
