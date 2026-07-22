# 2026-07-22 数据层结构优化交接

## Scope与阅读范围

- 起点：`34109bb`；本文件随本轮终点提交发布，不把撰写时工作树状态当作长期事实。
- 本轮按顺序复核了`README.md`、`docs/repository-layout.md`、`docs/design.md`、
  `docs/reproduction.md`、`docs/contest/比赛摘要.md`、`docs/advanced_plan.md`、
  `docs/analysis/2026-07-17-adaptive-workload-benchmark-audit.md`、最新progress/handoff、
  `experiments/EXPERIMENT_GUIDE.md`和`experiments/BENCHMARK_PITFALLS.md`，再对照当前源码/
  测试diff更新文档。
- 实现范围包括SSD run数据面、promotion/ref/cancel生命周期、backing预算、公平LRU、正式
  trace/replay、比赛scorecard和聚焦测试。没有修改vLLM源码。

## 当前实现

1. `run`使用预分配slot slab、内存catalog和条带I/O；`restart`保留强持久化独立文件事务。
2. run store按job/stripe全部成功后发布；restart store按完整key原子发布，批次允许部分失败，
   `completed_key_ids`只含已rename/index/catalog发布key。run/restart load均为job级staged
   all-or-nothing CPU commit；取消、失败、迟到完成和shutdown释放路径已显式建模。
   重叠store按existing/pending/new分账：pending不重复物理写，new仍可提交，run背压也不会
   覆盖另一个owner的pending终态；纯existing duplicate无I/O返回，不受无关写队列背压污染。
3. promotion以key为单位共享flight；consumer独立持有，联合prefix集合参与CPU预留，重叠读取
   可合并。单group标准几何允许从起点截断的完整部分prefix，其余tail重算。
   reserve前完整选中prefix按primary、active flight、secondary重新分类，真miss整请求
   fail-open，避免scan快照过期后形成前缀洞。
4. deferred backing使用已backed/inflight账本和有界burst EWMA，前台promotion/read优先。
5. `policy_mode=lru`不再运行Ghost/FTRL和详细feature学习，但共享相同deferred/urgent backing
   生命周期；`arc + deferred`因缺少一致ownership合同而明确拒绝。
6. trace v2为6场景×5阶段×16角色；生成器v6以同group最终prompt token-ID LCP约束reported
   prefix并让suffix补足。catalog保存reported/LCP token数和LCP token-ID SHA；正式入口用当次
   model-path tokenizer重算并写`token_lcp_verification`，tokenizer identity或证据不一致拒绝。
   每个manifest只固定一种arrival profile，三种profile分别物化。
7. reuse ledger和scorecard直接呈现四项比赛指标与系统开销，KV counter source受mode白名单
   限制；gate的统一token/rate还必须与各mode原始物理counter一致，并拒绝NaN/Inf、负数、
   非整数token、hit>eligible和rate错配；SAVER latency count与LMCache retrieve count须为正整数，
   APC external须为0。所有缺失、不兼容、未知来源或对账失败证据写N/A。
8. staging分配失败回滚读预算和活动引用；活动run slot延迟回收；取消不再隔离仍有效的restart
   payload，真实corruption仍保持quarantine门禁。
9. `promotion_gpu_load_completed`是三级权威GPU事件：按timestamp和同物理key验证SSD load→GPU
   complete，同run再验证store→load→GPU complete。`promotion_gpu_load_prepared`只作诊断；
   完成因果缺失时`reuse_tier`保持`cpu_or_ssd_unattributed`。
10. 普通键级因果可保留restart部分失败批次中已发布的`completed_key_ids`；严格功能资格仍要求
    SSD store/load failure均为0，不能把部分成功当成门禁通过。

长期说明见`docs/design.md`、`docs/reproduction.md`、
`docs/progress/024-data-layer-structural-optimization.md`；新坑位见
`experiments/BENCHMARK_PITFALLS.md`的BUG 38至45。

## 文档变更

- `docs/design.md`：run/restart物理布局、条带事务、共享flight、取消、部分prefix、backing和
  公平LRU不变量，补充scorecard及证据边界。
- `docs/reproduction.md`：正式v2生成/精确回放、reuse ledger、scorecard、run slab及promotion
  复现要求。
- `experiments/EXPERIMENT_GUIDE.md`：开发就绪前只做聚焦验证，增加v2物化和正式指标检查。
- `experiments/BENCHMARK_PITFALLS.md`：记录到达回放、共享恢复、run事务放大、LRU公平性、
  GPU完成因果、gate数值边界、token-ID LCP和store/load事务粒度坑位。
- `docs/repository-layout.md`及progress/handoff索引：登记新入口和本阶段报告。

## 离线trace工件

```bash
python experiments/generate_adaptive_trace.py \
  --model-path Qwen/Qwen3-1.7B \
  --output-dir tmp/formal-adaptive-v2-wsl-20260722 \
  --trace-version v2 \
  --context-len 4096 --suffix-len 128 --output-len 32 \
  --request-rate 2 --arrival-profile high_burst --seed 42
```

- 命令在已激活的`proj21-vllm`环境执行。
- `requests.jsonl`：480请求均为4096 prompt tokens，6场景×5阶段×16角色；280条
  prefix/suffix为3968/128，200条为3967/129。
- `generator_version=6`，`coverage.contract=formal-adaptive-v2`，144个prefix group，其中8个
  边界敏感group报告3967。
- trace SHA：`47c3ccd6aa224e4d34ae76d7ddb9dc766e4a42a000d78acdec19888259645a7d`。
- `arrival_profile.id=high_burst`，`arrival_profile.offsets_sha256`：
  `9c293126a9a0681ab164baac81052316488682ebcc2564f4d87804d04659d309`。
- runtime `token_lcp_verification.verified=true`，实际group LCP最小3967、最大4096；正式入口还
  要求manifest/runtime tokenizer identity完全一致，复核后再次读取的完整manifest对象也必须
  完全一致，不能只比较trace SHA。
- 这是WSL本地tokenizer的离线物化证据，不是服务回放、原生Linux或性能证据。其余
  `low_pressure`、`poisson`必须另建独立bundle，不能复用该manifest切换profile。

## 验证状态

- 本轮收口内容的最终本地完整回归：

```bash
python -m pytest tests/test_saver -q
# 491 passed in 14.50s

python -m compileall -q src/integration/vllm/offloading src/runtime experiments
git diff --check
# 均通过
```

- 独立架构审计随后发现并已关闭：reserve前ready key失效未重分类、SSD tier由独立计数
  拼接、prepared误作完成证据、gate内部counter/数值边界不一致以及run纯existing重复写误记
  背压。独立tester又发现并已关闭：
  严格MLT门禁可放过混合engine、run capacity/submit竞态漏传pending duplicate账目、因果事件
  缺少成功子集和失败不发布的直接断言。修复过程中的最窄回归为
  `61 passed`（policy/manager）、`53 passed`（SSD/metrics）、`108 passed`
  （competition/runner）。

- WSL只运行了规定的启动/正确性smoke：

```bash
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-offload --wsl \
  --model Qwen/Qwen3-1.7B \
  --output-dir tmp/wsl-structural-smoke-20260722
```

  结果为`5/5`请求成功、`exact_match=true`、服务无残留；工件见
  `tmp/wsl-structural-smoke-20260722/`，mmap清理证据见
  `tmp/saver_runtime/1784714120881719055-p28586-port18910/shared_mmap_cleanup.json`。
  本机实际为8 GiB WSL GPU，smoke没有制造SSD压力，`demote/promote/external_hit=0`，因此
  不能作为三级恢复、MLT或性能证据。
- 尚未运行本轮最终clean commit的原生Linux三级资格、restart/corruption/取消矩阵、正式
  trace v2服务回放或性能矩阵。

## 证据限制

- 本轮没有新的性能收益证据，不能宣称TTFT、吞吐、goodput、SLO、命中率、上下文扩展或
  系统开销已经改善。
- 本地单元测试只能证明代码合同，不能证明原生SSD介质行为、真实vLLM recovery或比赛收益。
- v2当前使用项目自有synthetic内容；接入公开语料前还需许可证、隐私和再分发审查。
- 部分prefix只资格化单KV group和`block_size_factor=1`，多group/非标准几何仍未验证。
- 所有原生环境必须实时记录实际设备和软件栈，不在文档硬编码某个GPU型号。

## 下一步

1. 本地完整回归已完成；后续代码若变化，先复跑并继续独立状态机审计，确认无引用、slot、
   future、catalog或mmap泄漏。
2. 原生Linux先做最小run/restart、条带失败、取消/迟到完成、重叠consumer、部分prefix exact
   门禁；失败即停止并修复，不启动最终矩阵。
3. 数据层门禁通过后只做一次锁定v2低压力exact replay连通性点，核对回放、reuse ledger、
   scorecard和资源窗口。
4. 最终系统性测试继续暂缓，直到P0/P1关闭、代表性定点无未解释结构退化、接口/指标合同稳定。
