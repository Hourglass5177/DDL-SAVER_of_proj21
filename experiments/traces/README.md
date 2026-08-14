# Trace 说明

业务 trace 只由注册的 `experiments/workload_generation/business_*.py` 和 canonical materializer 生成，
格式为 v3。输出目录包含：

正式 arm 只有 `lru`、`regret2_two`、`regret2_three`；旧 `chain`、offline replay、competition runner 已废弃并从
活跃实现删除，历史只保留在 Git。

- `requests.jsonl`：按 trace-global arrival offset 排序的实际请求 data plane；
- `manifest.json`：catalog、axis selection、窗口、score IDs、tier contract 和 registry binding；
- `events.jsonl`：由同一 rows/tokenizer 生成的输入 event stream。

正式 native run 会将这三份输入稳定读取为 bytes，重新核对注册内容后持久化到结果目录的 `inputs/`；执行
不会回读可变的调用方文件。server 为每个 formal request 写 terminal event；全部 request terminal 后还必须出现
`native_run_quiescent`，且 active/transfer/tier pending/primary inflight/promotion 全为零，barrier 通过后才冻结
`events/` 作为正式指标源。后续 output probe/isolation 使用隔离的 runtime event namespace，不得污染 formal events。

结果目录还必须保留 `resource-samples.jsonl`；scorecard 从输入 requests、输出 requests、formal events 和资源采样
重算 throughput、physical、外部 KV latency 与 resources。`process_start` 记录实际 Python、SAVER repo/module、
vLLM module path 与 worker role/rank/world size。

默认 8+2、容量轴和三臂矩阵的生成/复现命令见
[`docs/business-workloads.md`](../../docs/business-workloads.md) 与
[`experiments/EXPERIMENT_GUIDE.md`](../EXPERIMENT_GUIDE.md)。生成结果写到仓库外，不提交 trace、模型或运行
日志。

active-KV 是独立 +1 赛道，使用独立 trace/资格，不进入 business scorecard，也不与跨请求指标相乘。
正式云端 8+2 性能矩阵尚未运行，trace 生成或第三专家注册均不构成收益结论。
