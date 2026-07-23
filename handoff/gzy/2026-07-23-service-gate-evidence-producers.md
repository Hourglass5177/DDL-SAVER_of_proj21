# Shared-flight与Partial-prefix服务门禁交接

## Scope

- 分支：`gzy`
- 起始提交：`ad14a7a2c1be97ea88bd54f6a9ce8ded20aec3c1`
- 结果提交：本文件所在提交
- 日期：2026-07-23
- 长期计划：`docs/analysis/2026-07-22-repository-consolidation-and-native-gates.md`
- 稳定摘要：`docs/progress/026-service-gate-evidence-producers.md`

本轮只闭合P4服务证据生产器和严格判定，不运行最终性能矩阵、goodput、容量边界或消融。
没有创建分支，没有修改安装的vLLM/LMCache/PyTorch/CUDA，也没有改变完整块、refcount、
SSD事务和正命中定义。

## 决策

1. shared-flight与partial-prefix只能由`--service-gate-evidence`诊断入口运行；必须显式
   `saver-offload`、diagnostic metrics、run-scoped output和offload roundtrip。
2. runner只发布schema v2唯一请求身份账本和客户端可观察事实，reference/recovery/primer
   只保存回查ID；物理join/read/GPU完成和终态必须由原始manager事件重建。
3. manager候选逻辑位置来自vLLM prefix lookup顺序；只有GPU `complete_load`后的完成位置可
   作为external恢复证据。
4. 最终零状态取正常`request_finished`快照；shutdown清空状态和手写snapshot均无效。
5. partial使用真实token-ID prompt和显式、同源的vLLM/workload block geometry，一块primer确保
   reference/recovery缓存边界一致；默认reserve ratio落到manager最小一块。
6. 任一请求ID、精确phase、token摘要、位置、job/key、时序或状态字段缺失即失败，不从TTFT、
   APC counter或总external token反推。
7. raw result必须声明`diagnostic_only=true`和`performance_claim_eligible=false`，正式容量
   加载器再次拒绝该类工件，避免资格诊断进入性能结论。

## 修改

- `src/integration/vllm/saver_workload.py`
  - `WorkloadPhase`增加显式并发语义。
  - 新增`shared_flight`和精确token-ID `partial_prefix` workload。
- `src/runtime/saver_bench.py`
  - 新增诊断专用CLI组合约束、显式block size、request-ID header及严格响应回显。
  - 并发phase先创建全部任务，再由同一barrier释放；普通phase保持串行。
  - `service_gate_evidence`使用唯一身份账本和ID回查，partial额外记录token前缀摘要。
- `src/integration/vllm/offloading/manager.py`
  - flight完成事件增加消费者请求集合。
  - partial截断事件增加lookup顺序逻辑位置；GPU完成事件增加实际完成位置。
  - diagnostic模式发布正常请求生命周期的只读promotion/SSD read状态快照。
- `src/integration/vllm/offloading/ssd_tier.py`
  - stats分别增加活跃read/write key和引用计数，不暴露可写内部状态。
- `experiments/run_native_data_gates.py`
  - 直接运行两个公共服务门禁，不再依赖外部手工artifact。
  - 从规范客户端账本和raw events重建严格因果、位置、物理读和零状态；后台write不冒充
    promotion read泄漏。
- `tests/test_saver/`
  - 覆盖正常、错ID、`cmpl-`包装、缺GPU完成、逆因果、重复读、旧快照和泄漏状态。

## 本地验证

```bash
python -m pytest \
  tests/test_saver/test_native_data_gates.py \
  tests/test_saver/test_saver_bench_model_args.py \
  tests/test_saver/test_offloading_policy.py \
  tests/test_saver/test_offloading_ssd_tier.py -q
# 228 passed

python -m pytest tests/test_saver -q
# 605 passed

python -m compileall -q \
  src/integration/vllm/offloading \
  src/integration/vllm/saver_workload.py \
  src/runtime/saver_bench.py \
  experiments/run_native_data_gates.py
python src/runtime/saver_bench.py --help
python experiments/run_native_data_gates.py --help
git diff --check
# 全部退出码0
```

上述不是原生Linux真实模型或性能证据。本轮没有生成可引用的原生`MANIFEST.sha256`。
独立auditor三轮只读复核曾发现并推动闭合证据拼接、模糊phase、性能资格隔离和SSD读写
引用口径问题；最终320项审计聚焦测试通过，未发现P0/P1/P2。独立tester在最后一轮审计修复
前完成过594项全套复核；当前最终全套605项由主代理复验。

## 原生下一步

形成clean远端提交后，云端只按顺序运行：

1. 完整单元、短smoke、tier roundtrip和既有restart/corruption资格；
2. `expected-ssd-fault`已有安全hook定点；
3. 一个`shared-flight`定点；
4. 一个`partial-prefix`定点；
5. 前述全部通过后，一个锁定v2低压力connectivity点。

任一门禁失败立即停止后续步骤，保存command/environment/result/raw metrics/server log和
`MANIFEST.sha256`，先修复再重试。禁止转入最终矩阵、goodput、capacity或收益消融。

## 未解决

- 新生产器尚未在原生Linux真实模型上验证，不能宣称并发合并或partial恢复已通过。
- short-write、确定性queue saturation和真实crash仍无安全hook，保持`unsupported/N/A`。
- 当前固定单GPU、单模型、单KV group；多GPU/TP/PP/多group仍未验证。
- 正式性能、四项比赛指标、系统开销和在线适应收益继续冻结。
