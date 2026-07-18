# 2026-07-18 数据路径遥测 v4 交接

## Scope

- 在不改变准入、prefix预留、SSD事务、payload、refcount或策略动作的前提下，补齐4096及
  高压诊断需要的可归属遥测。
- 本记录随本次`fix: add data-path telemetry v4`提交发布。长期语义见
  `docs/design.md`和`docs/reproduction.md`；本记录不是性能结论。

## 修改

- `SAVERPrimaryTierOffloadingManager.prepare_store`新增`store_prefix_admission`：记录
  request ID、canonical逻辑content block数、物理group block数、已有CPU块、接纳/拒绝和
  请求的SSD backing块数。未启用admission时`existing_cpu_blocks`明确为`null`，不伪造0。
- `SAVERTieringOffloadingManager`新增有界的`promotion_queue_entered`、
  `promotion_reservation_wait`、`promotion_plan_reserved/released`和
  `promotion_fallback`字段：每个request只在等待原因改变时记录一次，包含owner、CPU
  reserve、prefix/missing块数、queue wait和plan elapsed。
- SSD完成事件新增无请求身份的`origin`：`foreground_store`、`deferred_backing`、
  `promotion_load`或`secondary_load`。异步job不按时间戳、key或最近请求归属到HTTP请求。
- `aggregate_metrics()`升级到schema v4，输出`store_prefix_admission`、
  `promotion_timeline`、`backing_execution`和`ssd_job_origins`。无样本的延迟仍为`null`。

## 本地验证

```bash
python -m pytest tests/test_saver/test_offloading_metrics.py \
  tests/test_saver/test_offloading_policy.py \
  tests/test_saver/test_offloading_ssd_tier.py -q
# 71 passed
```

覆盖了run-scoped聚合、旧schema兼容、scheduler请求级归属、promotion owner wait、异步SSD
origin和完整块SSD回归。完整`tests/test_saver`仍应在提交后运行；本地测试不构成原生Linux
恢复或性能证据。

## 下一步

1. 在云端新建detached clean worktree，先运行完整单元测试。
2. 只执行一个当前commit、4096、低RPS的SAVER定点诊断，保留原始metrics/manifest；不要启动
   matrix或goodput搜索。
3. 先用`promotion_timeline`、SSD phase、D2H/H2D phase、store/backing和资源窗口决定瓶颈，
   再提出最小的调度或准入改动。没有物理恢复、正确性和资源归属证据时不宣称性能改善。

## 后续测量更正（2026-07-19）

首个原生4096定点显示旧MLT事件的`latency_s`从CUDA launch之后才开始，而
`mapping_prepare_us`早于该起点，造成总延迟小于分段映射时间的错误口径。已将总计时前移到
handler接受任务时；这是指标正确性修复，不改变传输、准入或SSD行为。该修复后的原生定点需
重新采样，旧点只能用于定位相对分段，不能引用旧GPU↔CPU总延迟。
