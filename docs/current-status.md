# DDL-SAVER 当前状态（2026-08-15）

本页只记录当前 checkout 已实现的合同和本地检查，不记录云端或历史性能收益。

## 已实现

- `business_*.py` 已注册 8 个业务场景、2 个退化护栏；active-KV 明确为独立 +1 赛道，不进入 business matrix。
- 每个 tier profile 有 10 点 `working_set_blocks` 容量轴，覆盖 GPU、GPU+CPU、GPU+CPU+SSD 边界的
  before/at/after 与 overflow。
- `trace_request_count=160` 仅用于 smoke；`>=800` 才标记 `reportable`。正式 scorecard 只接受 reportable
  workload。
- `lru`、`regret2_two`、`regret2_three` 由唯一 arm registry 定义；`native_profile` 提供公共 runtime profile，
  `native_runner` 不接受自由 policy、容量或 server 参数。
- `regret2_three` 已注册 `expected_recovery_cost` 第三专家，并进入有界 GPU victim window；正式云端 8+2
  性能矩阵尚未运行，当前不能宣称第三专家收益。
- 旧 `chain`、offline replay、competition runner 已废弃并从活跃实现删除；历史只保留在 Git。
- `run_business_benchmark.py` 是唯一 8+2 matrix driver：按场景、10 点和三臂生成 plan，候选臂依赖同点 LRU，
  结果完成后生成 `scorecard.json`。
- native 输入以 bytes 稳定读取并持久化到 `inputs/`；全部 request terminal 之后，还必须出现
  `native_run_quiescent`，且 active/transfer/tier pending/primary inflight/promotion 全为零，才冻结 `events/`；
  probe/isolation 使用隔离的 runtime event namespace。
- `process_start` 记录实际 Python、SAVER repo/module、vLLM module path、role/rank/world size 与 PID。
  `resource-samples.jsonl` 是必需原始工件，scorecard 从
  输入 requests、输出 requests、formal events 和 resource samples 重算 throughput、physical、外部 KV latency
  与 resources。
- patched vLLM 将 manager 的 CPU/SSD/promotion/ref 后台工作计入 scheduler unfinished 状态，最后一个请求后继续
  零请求 drain step；最后 completion 的 one-shot latch 保证至少再推进一次完整 manager drain。quiescence
  reducer 对五项状态只接受精确整数零。scheduler 和 profile 规定的每个 worker rank 分别上报实际模块路径；
  rank 缺失、重复 PID 或 world size 不一致时结果不合格。
- matrix plan v3 直接绑定场景、容量点、arm、commit/dirty、模型、vLLM、逻辑块字节和公共 tier 资源；resume
  直接比较这些字段和完成状态，不使用内容摘要或内容封存。scorecard 还要求同一容量轴共享同一公共 profile。
- `ssd_bytes_to_use` 表示可用 KV payload；SSD tier 在已知物理 block 和 KV-group 数后，为每个 run-slab 槽补足
  60-byte 元数据空间，避免登记 224 个逻辑块却实际只有 223 个槽，并自然覆盖多 KV-group 模型。
- scorecard 每个场景固定输出五个指标组：跨请求有效上下文容量、连续物理复用率、总 token 吞吐、外部 KV 访问
  延迟、资源使用；不跨场景平均。
- 外部 CPU/SSD→GPU 完成事件显式记录 `prefill_scope=initial|post_preemption`。该身份直接来自 vLLM
  `Request.prefill_stats` 生命周期，并沿 lookup、promotion scan/plan、load attribution 和 reducer 传递；只有首次
  prefill 参与跨请求物理前缀归因。抢占后的请求内恢复仍纳入外部访问延迟和严格 KV-group 校验，但不冒充跨请求
  命中，也不会因与首次位置重叠而误判整次运行无效。
- load 的逻辑位置以 vLLM 当前 lookup batch 逐键提供的 offset 为权威来源，与 promotion 的 CPU/SSD 来源归因
  解耦。只有全部 loaded key 都有无冲突的验证位置时才授予 `full_prefix`；位置缺失、重复冲突或不完整 batch
  均降为 `load_batch_only`。这同时覆盖多 KV-group、异步 pending→ready 重试和逆序 lookup，promotion scan/plan
  不得用派生顺序覆盖上游位置。

## 本地检查

2026-08-15 在 `proj21-vllm` 环境完成 Release 全仓复核：`662 passed, 20 warnings`（12:04）。受影响文件 Ruff、
`compileall` 和 `git diff --check` 通过；违规的内容摘要与内容封存实现已从 `src/experiments/tests` 删除。
随后针对 SSD 精确容量与 matrix 恢复绑定完成 `61 passed, 20 warnings` 的定向复核；首次 prefill 与抢占恢复
归因修复完成 `166 passed, 2 warnings` 的定向复核，并完成 Release 全仓 `670 passed, 20 warnings` 复核。
lookup batch 权威位置修复及独立审计后，相关生命周期、prefix closure、scorecard 与 runner 回归完成
`136 passed, 2 warnings`，并完成 Release 全仓 `675 passed, 20 warnings` 复核；受影响文件 Ruff、
`compileall` 与 `git diff --check` 通过。
测试通过不等于云端性能收益，只有完整 8+2 scorecard 产生后才可讨论五指标结论：

```bash
python -m src.runtime.native_runner --help
python -m experiments.run_business_benchmark --help
python -m pytest tests/test_saver -q
python -m compileall -q src experiments tests/test_saver
git diff --check
```

## 当前唯一任务

已完成且不重做：本地 8+2 workload/matrix 重构、v2 排空修复、GPU 有界第三专家接入、摘要/内容封存体系删除和
Release 全仓复核。云端独立目录的首个 160-request LongDoc/LRU smoke 已闭合：160/160 请求成功，连续物理复用
`29376/29376=100%`，总 token 吞吐 `1640.86 token/s`，外部 KV 访问延迟
`1681.42 us/physical-key-block`；实际 cache geometry 为 GPU/CPU/SSD=`160/192/224`，event barrier、quiescence、
输出资格、tier pressure 与资源采样均有效。该点 WSS=144，属于低压正确性 smoke，不能用于性能收益结论。
800-request、WSS=576 的原生诊断进一步发现两个测量合同缺口：vLLM API 的 `cached_tokens` 只覆盖首次
scheduled prefill，而后续抢占恢复仍会产生合法 external-load；此外一个首次 CPU 恢复 batch 因 promotion 临时
状态丢失而退回不可信的 `prepare_key_order`。当前实现分别用显式 prefill 生命周期和逐键验证的 lookup batch
位置闭合；独立审计发现并阻断了 promotion 派生位置覆盖权威位置的问题，逆序、冲突、异步重试和 promotion-plan
路径均已加入回归。旧运行仅保留作根因证据，不进入正式结论。下一步是在新事件合同上重跑该三臂代表点，再根据
真实 ERC 漏斗决定策略单变量优化与正式 8+2 容量轴执行顺序。第三专家收益在合格三臂云端结果产生前保持
“尚未证实”。
