# Digest 缓存边界合同更正（2026-07-18）

## Scope

- 起点：`adb4384`；终点：本报告所在的版本控制提交。
- 范围仅包括 benchmark 正确性合同、trace-pair 诊断和文档；未修改 SAVER payload、SSD
  事务、MLT、refcount、策略动作或 vLLM 源码。
- 原始 cross-boundary 工件仍位于云端隔离 worktree；本地尚未重新核验其 manifest、cleanup
  marker 与 PID 残留，因此本报告不把其转写为新的原生性能或根因结论。

## 决策

`cold/full-prefill` 与 `cached/open-tail` 的输出摘要比较不再是 formal goodput 的硬门禁。
它们经过不同的缓存和数值执行边界，差异只能作为`numerical_path_diagnostic`保留。正式点仍
严格要求锁定 trace、请求绑定、零错误、token 长度、SLO、物理命中、策略归属和资源窗口。

同边界严格正确性没有放宽：SAVER 功能/容量继续以 GPU APC reference 与 external recovery
对照；新增 APC `same-boundary`诊断以`primer -> reference -> candidate`验证两个正 APC
命中具有相同 cache boundary 且输出严格一致。跨模式仅要求请求集合完整；不同 RPS 或动态
batch下的 digest 差异仅报告，不再否决 evidence validity。

## 修改与验证

- `src/runtime/adaptive_metrics.py`：拆分 integrity、same-boundary 未覆盖状态和跨边界/跨模式
  数值路径诊断；新增不把摘要差异作为证据否决的汇总逻辑。
- `experiments/run_competition_metrics.py`：goodput point 使用 integrity 硬门禁；跨模式摘要
  只写入诊断字段，仍以请求集合完整性验证比较资格。
- `src/runtime/saver_bench.py`：增加`--trace-pair-diagnostic-mode same-boundary`，使用两个
  trace pair 派生六个 primer/reference/candidate 请求，并核对正缓存边界和严格输出。
- 本地聚焦验证：

```bash
python -m pytest tests/test_saver/test_competition_metrics.py \
  tests/test_saver/test_trace_pair_diagnostic.py \
  tests/test_saver/test_saver_bench_model_args.py -q
# 99 passed
```

这证明合同与诊断入口，不证明原生 Linux APC、SAVER 三级恢复或性能收益。

## 原生复验任务

在当前 clean commit 的云端 isolated worktree 中，对已记录的两个 pair 各做 fresh service
运行三次：默认生产 backend、单并发、`same-boundary`模式。每次保存 command、environment、
server log、raw SSE、`trace_pair_diagnostic.json`、`MANIFEST.sha256`和共享 mmap cleanup。
reference/candidate 的`cached_tokens`必须相同且为正；若输出仍不同，只报告 APC 同边界诊断
失败，不归因 SAVER，也不放宽功能门禁。停止继续枚举 attention backend。

## 风险与下一步

- 当前云端连接尚未在本轮恢复，原始 cross-boundary/TRITON 工件仍待只读核验。
- 同边界 APC 诊断与四模式功能资格通过后，先做 80 请求低 RPS 连通性点；再开始 2048/4096
  定点与 goodput 搜索。
- 4096 的前台恢复、CPU工作集和后台写争抢仍是独立性能问题，不能因本合同修正而宣称改善。
