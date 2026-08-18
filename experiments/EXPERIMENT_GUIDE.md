# 原生实验指南

仓库只有一条正式业务运行链：

```text
business_*.py 注册表 → canonical materialize → run_business_benchmark
→ native_runner → vLLM/SAVER → scenario scorecard
```

正式系统固定为 `saver`、`lmcache`、`native`、`vllm_apc`。SAVER 内部策略是
`LRU + reuse_prefix` 双专家 Regret2；旧第三专家、offline replay 与 competition runner 不进入矩阵。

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

正式矩阵固定以下四个系统，并按表中顺序运行：

| ID | 注册语义 |
|---|---|
| `saver` | 三级 last-copy + 双专家 Regret2 |
| `lmcache` | LMCache 0.4.7 的 CPU + local-disk offload |
| `native` | 关闭 prefix caching 的纯 vLLM |
| `vllm_apc` | GPU-only vLLM APC，也是跨请求容量分母 |

旧十点轴只保留为注册容量锚点：

- `tier-b16-g160-c192-s224`：`144, 160, 176, 336, 352, 368, 560, 576, 592, 704`；
- `tier-b16-g512-c1024-s2048`：`480, 512, 544, 1472, 1536, 1600, 3456, 3584, 3712, 3840`。

`trace_request_count=160` 只用于 smoke，`400` 用于候选阶段观察在线学习且不进入正式结论；
`800/1600/2400/3000` 才可 report。正式测量在每个“场景 × 系统”的一条长 trace 内按 scored window
逐步扩大可复用工作集，一次得到压力曲线和最大连续合格边界。完整 8+2 共 40 次运行；先跑 8 个业务场景，
再跑 2 个护栏。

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
  --logical-block-bytes 2359296 \
  --plan-only
```

确认 plan 后去掉 `--plan-only` 执行。默认 `--catalog all` 和全部四个系统；`--catalog`、`--arm` 可重复选择
注册子集。`--output-root` 必须在仓库外；driver 要求源码树干净，并把未完成 attempt 放在自有 scratch 中。
完整矩阵在一个固定 tier/轴组合执行 40 个长 run。Qwen3-4B、BF16、16-token block 的正式校准值
固定为 `2359296`；更换模型、KV dtype 或 block size 时必须重新计算，不能沿用该值。

单点 native runner 的真实参数是：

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

runner 只从 `--arm` 查 registry，并从 manifest/模型/仓库/环境/SSD 构造 common profile。不存在自由
策略或专家参数。四系统使用相同模型、trace、arrival、GPU block 数和请求配置；LMCache 与 SAVER
各自绑定自己的外部存储实现，native 关闭 APC，vLLM-APC 不使用外部存储。

## 3. 五指标 scorecard

每个场景都输出同五个指标组：

1. 跨请求有效上下文容量：从最小点连续通过后，取边界点 tokenizer 实测的可复用完整 prefix blocks 及相对
   GPU-only vLLM APC 倍率；若最早 scored window 已超过 GPU 且 APC 未通过，结果明确标注
   `gpu_physical_capacity_anchor`，不伪称为实测 APC 边界；
2. 连续物理 prefix reuse rate；
3. 总 token 吞吐；
4. 外部 KV retrieval 的平均访问延迟；GPU-only 系统没有外部访问时为 `N/A`；
5. 资源使用：CPU、RSS、进程 I/O、GPU memory、SSD footprint。

`runtime_qualification` 是边界判定，不是平均分。scorecard 按场景保存 progressive windows 和容量边界，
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

active-KV 是独立的单请求 +1 赛道，不进入 8+2 catalog 或 business scorecard。冻结指标是相对 native
GPU-only 单请求容量的最高完整请求 KV footprint；当前已闭合下界为 `287/159 = 1.805031x`。
其 workload、输出 oracle、scratch geometry 和资格单独记录，不与跨请求倍率相乘。
business common profile 固定关闭 active-KV streaming。

## 6. 发布前本地检查

```bash
python -m src.runtime.native_runner --help
python -m experiments.run_business_benchmark --help
python -m pytest tests/test_saver -q
python -m compileall -q src experiments tests/test_saver
git diff --check
```
