# 并发恢复与部分前缀服务证据生产器

## 阶段目标

本阶段补齐仓库收敛审计中留下的两项P4阻塞：真实重叠请求的shared promotion flight，以及
同缓存边界的partial-prefix恢复。目标是让原生Linux最小门禁能够从服务实际产生的客户端
事实和manager物理事件得出结论，而不是放宽判定器或手工补JSON。

详细约束和原生执行顺序见
[`docs/analysis/2026-07-22-repository-consolidation-and-native-gates.md`](../analysis/2026-07-22-repository-consolidation-and-native-gates.md)。

## 实现

### 诊断专用公开入口

`saver_bench.py --service-gate-evidence`只允许：

- `--connector-mode saver-offload`；
- `--metrics-mode diagnostic`；
- `--workload shared_flight`或`partial_prefix`；
- 显式run-scoped `--output-dir`；
- `--require-offload-roundtrip`。

该入口自动启用vLLM request-ID header，拒绝smoke、trace-pair、扩展搜索和普通workload。
两个workload脱离该入口会在启动前失败。原始工件顶层标记`diagnostic_only=true`和
`performance_claim_eligible=false`，正式容量结果加载器也会拒绝这类工件。

### Shared flight

- 复用tier-stress的warmup、GPU-resident reference和GPU/CPU/SSD压力。
- 最后先创建两个完全相同prompt、不同`X-Request-Id`的恢复任务，再由同一barrier释放。
- 客户端以schema v2唯一`request_identity`账本保存请求/响应ID、精确phase、prompt SHA、
  prompt/cached/output token数和output SHA；reference/recovery只保存回查ID，不能拼接副本。
- manager的flight完成事件保存完整消费者集合；判定器要求
  `waiter -> SSD load -> 每consumer request job -> flight -> 至少一次完整GPU restore`
  因果闭合。
- 物理SSD读取按唯一key只能发生一次；未重复H2D的consumer只能归类为GPU-resident reuse，
  不得另算一次external transfer/hit。
- 最终零状态取最后一个正常`request_finished`快照，不使用shutdown清场。

### Partial prefix

- 通过本地真实tokenizer构造token-ID prompt；tokenizer不可用时失败，不做字符估算。
- primer固定为一个完整逻辑block；显式block size同时传给vLLM和workload，full prompt包含
  多个完整block和非零开放tail。
- 固定受控`no_ghost_ftrl`/LRU驱逐profile，并按真实KV geometry只为该诊断补足完整reference
  的CPU容量；结果记录requested/effective/minimum CPU预算与有效policy mode。
- 顺序为`primer -> full reference -> 三级压力 -> full recovery`，reference与recovery都只从
  同一个完整block开始复用。
- manager按vLLM prefix lookup顺序记录候选逻辑位置，在GPU `complete_load`成功后记录实际
  完成位置，并在请求结束后发布只读状态快照。
- 判定器要求同一selected key先SSD publication/complete，再沿SSD load→job→flight→GPU
  完成；候选和完成位置均从0连续、首个重算位置紧随其后，并对账block/byte/token、SSD
  job/key、external tokens、prompt边界、API cached tokens和输出摘要。
- primer token-ID摘要必须等于reference/recovery对应前缀摘要；请求样本按
  `rid + phase + prompt_tokens + cached_tokens`绑定，phase只能取该workload的精确枚举。
- 该资格只证明主数据面在受控LRU下的partial SSD恢复，不证明默认SAVER策略会驱逐热prefix。

## 不变量

本阶段没有修改：

- vLLM、LMCache、PyTorch或CUDA源码；
- CPU分配、ref count、protected key和promotion所有权；
- SSD格式、namespace、checksum、发布顺序和正命中定义；
- 默认benchmark和正式四项指标入口。

新增manager状态均为diagnostic模式下的只读遥测。SSD stats将活跃read/write key与引用
分别报告；promotion终态只要求read/promotion状态归零，不把无关后台write误判为泄漏。

## 本地验证

```bash
python -m pytest \
  tests/test_saver/test_native_data_gates.py \
  tests/test_saver/test_saver_bench_model_args.py -q
# 202 passed

python -m pytest tests/test_saver -q
# 695 passed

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

测试覆盖请求账本缺失/重复/脱离、精确phase、token摘要错配、请求ID错配及vLLM `cmpl-`
包装、候选位置未实际GPU完成、中间洞、逆因果、重复物理读、缺消费者GPU完成、旧零快照
覆盖新泄漏、后台write与promotion read区分、顶层性能隔离声明、普通benchmark误用入口、
phantom job、单block多key和错误物理bytes。未参与实现的auditor先发现Qwen3-4B旧geometry
低估、job/load/key假阳性和payload bytes未对账；修复后最终复核未发现遗留P0/P1/P2。

## 证据边界与下一步

上述结果只证明本地代码合同，不证明原生Linux真实并发一定合并、partial-prefix一定完成
物理恢复或当前提交性能达标。下一步必须在clean远端提交上只运行：

1. 单元、短smoke和既有三级/restart资格；
2. 已支持的预期SSD故障；
3. 一个shared-flight定点；
4. 一个partial-prefix定点；
5. 全部通过后，一个锁定v2低压力connectivity点。

short-write、queue saturation和真实crash仍缺安全hook，保持`unsupported/N/A`。正式goodput、
容量边界、完整矩阵和策略/压缩/MLT收益继续冻结。
