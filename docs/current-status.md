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
- matrix resume 直接核对场景、容量点、arm、profile 字段和完成状态，不使用内容摘要或内容封存。
- scorecard 每个场景固定输出五个指标组：跨请求有效上下文容量、连续物理复用率、总 token 吞吐、外部 KV 访问
  延迟、资源使用；不跨场景平均。

## 本地检查

2026-08-15 在 `proj21-vllm` 环境完成 Release 全仓复核：`662 passed, 20 warnings`（12:04）。受影响文件 Ruff、
`compileall` 和 `git diff --check` 通过；违规的内容摘要与内容封存实现已从 `src/experiments/tests` 删除。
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
Release 全仓复核。下一步是在云端独立干净目录验证补丁与模型环境，先运行一个 160-request 单点 LRU smoke；
smoke 的输出、quiescence、资源采样或磁盘增长不合格则停止正式矩阵并修复，全部合格后才启动可恢复的 8+2 三臂
矩阵。第三专家收益在云端结果产生前保持“尚未证实”。
