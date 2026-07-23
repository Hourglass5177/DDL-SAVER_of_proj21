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

## 原生Linux最小验收

P6已在clean提交上按顺序闭合，详细命令、环境、工件和限制见
[`handoff/gzy/2026-07-23-native-p6-minimal-gates.md`](../../handoff/gzy/2026-07-23-native-p6-minimal-gates.md)：

1. 既有单元、短smoke、三级/restart资格保持通过；
2. `4ac882f`的expected-fault通过，禁止重复运行；
3. `da52219`的shared-flight通过，禁止重复运行；
4. partial-prefix首轮真实失败，经受控LRU、动态CPU容量和严格物理血缘修复后在
   `8c01b26`通过；
5. 实际Qwen3-4B tokenizer的480请求`low_pressure` v2 trace通过静态合同和token-LCP复核；
6. `8c01b26`上唯一一次connectivity完成480/480、零请求错误，全部严格证据检查通过并观察到
   SSD物理复用；该点明确`performance_claim_eligible=false`。

connectivity总体SLO成功率为0.94583，shift/recall分别为0.8125/0.91667；30组重复prompt中
有1组冷完整prefill与缓存开放tail的output digest不同。serving结果无法证明两者处于同缓存
边界，因此该差异只作为数值路径诊断保留，不能归因payload，也不能写成exact或性能通过。
partial-prefix同边界reference/recovery已exact，但后续正式跨connector仍须使用统一baseline
digest合同。

## 证据边界与下一步

P6只证明当前单GPU、单模型主数据面具备预期故障fail-open、shared flight、部分prefix和
正式trace编排连通能力，不证明goodput、容量、默认策略收益或比赛四项指标达标。
short-write、queue saturation和真实crash仍缺安全hook，保持`unsupported/N/A`。

下一阶段进入P7 codec/legacy收敛与P8测试就绪整改；在SLO短板、跨connector digest合同、
默认路径结构性性能和剩余失败语义完成评审前，正式goodput、容量边界、完整矩阵和
策略/压缩/MLT收益继续冻结。
