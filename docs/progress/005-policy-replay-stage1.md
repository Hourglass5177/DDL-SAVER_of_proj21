# 策略回放Stage 1本地实现

## 阶段结论

Stage 0已经提供策略隔离访问流、LRU/Belady/current-SAVER回放、raw source对账和最小
diagnostic decision链。本阶段继续闭合“如何公平评价新策略”和“如何证明离线回放等于原生
决策”两条链，但没有运行正式Qwen实验，也没有改变生产默认策略。

实现检查点`b796456`和状态检查点`3713b70`均已推送到`origin/gzy`。

ljx首轮结果中LRU命中4090块，ARC 3853块，SIEVE与value-density都为751块。该结果足以
拒绝当时实现直接进入生产，却不足以证明策略方向无效：旧评价只统计散点resident hit，
SIEVE/value-density又分别存在bounded窗口状态越界和不可解释score问题。Stage 1因此把
主指标改为从token 0开始的连续可用prefix，并先修复adapter语义再比较。

## 已完成

### 评估与门禁

- `saver.policy-eval-run.v1`绑定运行身份、trace role/layout、模型/geometry、capacity/mode、
  策略源码/config、输入工件SHA和dirty状态；
- `saver.policy-evaluation.v1`同时报告普通hit、连续prefix、phase/scenario、策略选择区间
  墙钟elapsed（历史字段`decision_cpu_ns`）及成本；
- `saver.policy-comparison.v1`同时比较LRU和bounded Belady普通命中上界，拒绝身份漂移、oracle泄漏、
  fallback、semantic不稳定、成本缺失、连续prefix不增、净节省不正或超过oracle上界；
- `saver.policy-alpha-selection.v1`只允许alpha 1/2/3，在calibration上按最大净节省、
  最小选择elapsed p95、最小alpha确定唯一配置。

连续prefix对每个request从`token_start=0`开始计数；第一个miss后，后续孤立resident block
只属于普通hit，不再计入有效上下文。净节省为连续prefix避免的重算时间减CPU→GPU load
和策略选择区间墙钟elapsed，
cost profile缺失或身份不匹配时为`N/A`。

`compare/select-alpha`只接受source-first证据：上游trace/manifest/model、共同canonical
access/manifest/cost以及各策略decision trace/run manifest；已有evaluation只作阅读，
不参与资格判定。calibration固定Synthetic adapter、480×4096、suffix128/output32、
high-burst 2 RPS和seed42，并在alpha选择前重生成逐字比较。分析器逐步
重建resident/candidate context，正式heldout还重跑三方policy semantics。cost-profile v2
绑定canonical raw samples SHA，资格路径会重聚合逐字核对；完整cost SHA、
commit/model/context和可选revision/tokenizer/geometry必须闭合。

### 固定heldout

新增`policy-heldout-v1`布局，冻结：

- Qwen3-4B revision
  `1cfa9a7208912126459214e8b04321603b3df60c`；
- 480 requests、4096 context、128 suffix、32 output；
- high-burst、2 RPS、seed `20260731`；
- 固定`SyntheticEngineeringContentAdapter`与content salt
  `ddl-saver-policy-heldout-v1`；
- cold_start/learn/shift/adapt/recall的scenario分别左旋1/2/3/4/5。

生成器拒绝替换heldout content adapter；资格验证用冻结tokenizer和全部固定参数重生成
完整trace逐字比较，并复核layout contract、salt、phase/scenario顺序及role。默认canonical
路径未改变；旧trace不会被自动改写。

### 离线策略

- SIEVE full保留精确FIFO/hand语义；bounded只读写当前candidate window；
- ARC把hit、ghost adaptation、capacity、`p`和victim变化形成pending projection，只在成功
  feedback提交，失败清除；
- value-density v2保留为冻结对照，同时输出真实可解释score；
- prefix-density v3只从已观测access和成功feedback维护有界shadow，按orphan、
  `frequency/(age+1)^alpha * recompute_cost * span/logical_bytes`及固定tie-break选择；
- 全部普通adapter无法读取oracle、future、payload、allocator、ref或异步状态。

### 原生reference

diagnostic producer补齐每个decision独立重现所需的完整resident、候选signals、native
mapping、filter、FTRL weights/config/step、必要RNG前态、state digest和
selected→applied终态闭环。materializer只接受raw native事件，并用request position、
logical position和KV group联结正式access authority；不能靠手写normalized事件伪造。

reference replay重建LRU或current-SAVER并逐decision比较。当前raw数据没有runner/spec
revision/config及token-derived native hash/namespace authority；request-position联结只作
诊断，snapshot固定`native_ab_eligible=false`，P4保持`unsupported/N/A`。commit/dirty、
唯一scheduler owner、filter、state digest、future隔离或applied终态任一不闭合即拒绝。
snapshot同时绑定access/raw SHA；逐key applied事件必须按index/count和时间顺序位于decision
与terminal closure之间。reference replay会先从raw/access重建snapshot并逐字比较，手写
snapshot没有资格。

## 责任边界

gzy负责核心回放、合同、CLI、工件、heldout、native producer/materializer、正式门禁、
生产集成和最终审计。ljx只负责`experiments/policy_replay/policies.py`中的离线adapter算法
及其算法说明、复杂度、config/source/semantic SHA；不得修改核心回放、生产默认策略、
SSD、payload、allocator、ref count或async状态。

## 本地验证

```text
两个受影响测试文件：103 passed
tests/test_saver --collect-only：严格200项
tests/test_saver全集：200 passed
module boundaries：passed
repository hygiene：passed
compileall：passed
policy_replay CLI help：passed
git diff --check：passed
独立tester：NO-BLOCK
最终独立auditor：NO-BLOCK
```

测试总数已经达到上限；新增断言继续合并到现有表驱动测试，不增加收集项。
tester还独立完成calibration/heldout各自480×4096双生成，均确认deterministic，并验证
伪造cost聚合值不能绕过raw samples重聚合。

## 下一阶段与停止条件

收到新的明确实验Go后，顺序固定为：

1. canonical只作calibration，固定1 GiB/`1073479680` bytes、bounded模式和同一cost；
2. LRU、bounded Belady及全部候选运行一次确定性repeat，在alpha 1/2/3中冻结winner；
3. 固定heldout只运行LRU、bounded Belady和冻结winner，禁止heldout调参；
4. 先接入revision/config与native hash/namespace authority，再在同一clean commit采集
   LRU/current-SAVER native snapshot并达到逐decision 100%重现；
5. 只有以上门禁全部通过，才讨论显式非默认production adapter和单固定点原生A/B。

身份、capacity/mode、cost、semantic、fallback、连续prefix、Belady普通命中上界、native mapping、
state digest或selected→applied任一失败立即停止。正式Qwen工件、原生A/B、吞吐、有效上下文
扩展、物理命中率、延迟收益、goodput搜索、容量、完整消融和最终矩阵目前均未完成，项目
正式性能继续No-Go。

详细实现与首轮结果解释见
[Stage 1分析](../analysis/2026-07-31-policy-stage1-implementation.md)。
