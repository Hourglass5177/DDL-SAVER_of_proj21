# DDL-SAVER 当前状态

> 最后核对：2026-08-04。本文是唯一动态状态入口，只保存继续工作必需的事实。稳定架构见
> `docs/`，详细证据见`docs/analysis/`，历史执行过程由Git保存。

## 1. 当前路由

### 已完成且不重做

- vLLM公开Offloading接口上的唯一主数据面、SSD次层、promotion、MLT、策略适配和物理遥测
  已收敛；旧connector和第二套catalog/payload/storage已退休。
- Qwen3-4B单GPU三级恢复、persistence、shared-flight、partial-prefix、MLT off/auto/on、
  same-boundary正确性及online/LRU最小配对已有提交和工件。
- 策略回放Stage 0/1、`arc-lru-window.v2`实现及合同已经完成；核心严格`200 passed`、相关
  两文件`103 passed`和静态审计证据不因工作流调整重跑。
- 同一canonical calibration上的LRU、v2 bounded/full和bounded Belady各两遍回放已完成；
  可再生的大decision trace在摘要与SHA闭合后已经清理。

### 当前唯一任务

用户已书面指定第一个策略性能冲刺：实现并证伪“基于事务Ghost反馈的压力条件化Prefix专家
混合”（暂称`ghost-pace`）。当前只允许策略层、policy replay adapter、直接合同、聚焦测试和
必要遥测接线；不修改SSD、payload、allocator、ref、promotion或异步数据面。

本地实现阶段已经完成：生产非默认mode规范化为`pace`（接受`ghost-pace`别名），离线policy
ID为`ghost-pace.v1`；两侧共享三专家、压力EWMA、fast/slow乘法权重和事务Ghost原语。回放
pressure/window/outcome/timing/eligibility合同及PACE native snapshot重现已闭合。聚焦验证为
`35 passed`，全集collection仍严格`200`项，`compileall`、module boundaries、repository
hygiene与`git diff --check`通过；没有运行
任何性能点，所有上下文/吞吐/命中收益仍为`N/A`。详细见
[实现与合同审计](analysis/2026-08-04-ghost-pace-implementation-and-contract-audit.md)。

生产压力采样已按完整逻辑块修复：任一KV group缺失才可确认miss，全部预期group resident才
确认hit，未闭合观测保持未知并计数；不再用首个物理group冒充逻辑命中状态。
回放Ghost与access/reuse历史也已对齐生产ready事务：需求到达只暂存，只有事件/content匹配的
成功逻辑hit/insert才提交历史并消费Ghost，失败insert两者都不学习；回放
不可同义观测的`shared_prefix_degree`和`dependent_count`都保持未观测，不再填伪0或相邻次数。
同理，回放`token_start`已对齐生产的首次观测稳定语义，owner完成状态`is_complete`保持未知，
不再用“KV group齐全”冒充。

底层与competition runner现已显式接受并记录`--saver-policy-mode pace`，默认仍为`saver`；PACE
不通过`ablation`伪装，物理资格诊断继续独占确定性LRU且拒绝该selector。
生产淘汰学习还要求“本轮有效proposal + 实际删除”同时成立；进入下一次decision仍未应用的
proposal会被丢弃，策略异常/非法结果触发的LRU fallback以及任何无proposal物理淘汰都不写入
Ghost或更新专家。
多KV-group淘汰已改为只在原`max(64,4*n)`物理窗口内按native content分组评分，再精确返回
`n`个物理key；不会因group在LRU顺序中交错而一次拆散多个不同逻辑块。PACE Ghost也以逻辑
content为单位：同一次逻辑淘汰只登记一次，只有同一请求的全部预期group真实ready后才消费
一次反馈。逻辑bounded replay仍缺少生产物理group的真实LRU交错顺序；单group固定点可精确
投影，多group结果只能作完整逻辑块代理并保持native资格false，最终须由native snapshot及
物理完整group reconciliation闭合。
遥测已把物理删除、learner commit和权重算法分账：`eviction_count`继续表示物理删除兼容计数，
新增`policy_eviction_learner_commits`与`pace_logical_eviction_commits`表示真实学习提交；PACE
权重更新进入`pace_weight_updates`，不再被兼容字段`ftrl_updates`误称为FTRL。
完整ready判断按`request/content`增量累计group index，单次回调平均`O(1)`；不扫描请求的全部
ready key，状态在rollback/finish/reset边界清理。
`reuse-density`已修复为由确认的`reuse_count`主导，仅对`access_count-1`保留0.10的健壮性项；
首次access不再冒充reuse，因此高压scan/churn的一次性对象不会仅因被装入一次就获得热点保护。
生产、replay和native snapshot共同绑定评分身份
`pace.recency-reuse-prefix.v2.confirmed-reuse-primary`；旧公式不能用相同snapshot身份静默重放。

Fast执行前预检新增并修复三项比较器缺陷：calibration不再被`heldout_trace`固定误杀、
calibration CLI不再强制heldout专用参数、calibration/heldout CLI都会重新执行三方source
decision semantics；PACE source重建也不再错误接收cost profile。原聚焦集合重跑为
`35 passed`，对应`compileall`与`git diff --check`通过。

性能回放仍未启动。云机启动后已恢复连接；RTX 4090空闲、数据盘余量约41 GB且没有活动
policy replay/vLLM进程。云端常驻`proj21`停在旧commit且有历史未提交修改，必须原样保留，
后续使用独立clean clone。剩余执行前阻塞是冻结cost profile绑定`02831a5c`，而当前run须绑定
本轮clean checkpoint；即使两commit之间只有文档变更，也不能静默改写旧profile身份或把
dirty代理冒充合格Fast结果。

本次Fast冲刺冻结为：

- **瓶颈**：生产victim学习器看不到资源压力，连续prefix价值只被间接建模，且victim与
  store/backing/load学习相互割裂；
- **项目最终指标顺序**：原生有效上下文扩展倍数、confirmed goodput/吞吐、物理连续prefix
  命中，最后才是平均访问延迟；当前逻辑Fast不能证明前两项，只用连续prefix命中作筛选代理；
- **本次Fast主要指标**：canonical calibration上的连续prefix命中率/命中tokens；
- **固定点**：既有480×4096、suffix 128、output 32、high-burst、seed 42、455 blocks、
  bounded物理key候选合同（`max(64, 4*n)`，再按KV group换算完整逻辑块）和同一cost profile；
- **baseline**：同数据面、同候选合同的bounded LRU；
- **最小值得继续的收益**：连续prefix命中率至少高`0.25`个百分点，且现有代理
  `net_prefix_saved`严格高于LRU；
- **guardrail**：允许用至多`3x` eviction-decision total-wall P95换取显著主指标收益；该逻辑
  timing不含所有hit/access维护开销，完整策略成本留给原生吞吐/profiling；保持上述有界LRU物理
  候选窗口、`O(window)`、事务化feedback、无未来/phase/scenario标签泄漏、缺失信号保持
  `None`；
- **证据边界**：逻辑回放只作Fast筛选，不宣称物理命中、有效上下文、TTFT/E2E、吞吐或
  goodput收益。

### 下一步

下一步先恢复云机连接并闭合当前代码身份的cost authority；在这两个前提成立前不启动回放。
随后只运行一次上述Fast固定点的LRU、Ghost-PACE和bounded Belady source-first比较；不得
运行heldout。只有达到最小收益并重复同一固定点仍成立，才冻结semantic SHA并申请heldout
Go；heldout通过后，原生策略A/B、有效上下文容量边界和confirmed goodput搜索仍需分别书面
Go。当前`Go`继续覆盖这个已登记固定点，但不授权为解决成本身份而擅自运行新的原生成本采样。
正式native runner的PACE直选参数已经闭合；revision/content authority仍须在原生Go前补齐。

### 立即停止条件

- 修改超出策略、replay、直接合同、聚焦测试和必要信号接线的范围；
- Fast固定点未达到`+0.25 pp`连续prefix或代理净节省不严格高于LRU；
- eviction-decision total-wall P95超过LRU的`3x`，或状态/选择复杂度超出`O(window)`；在
  `1–3x`范围内不得
  仅因变慢否决能显著提高上下文/吞吐/连续prefix命中的候选；
- 收益只来自未来信息、phase/scenario标签、窗口外逐对象状态或非事务feedback；
- 未取得专项Go就运行heldout、原生A/B、goodput、容量搜索、完整消融或最终矩阵；
- 把逻辑回放、成本代理、connectivity或diagnostic写成原生GPU/TTFT/E2E/goodput收益；
- 删除未完成摘要/SHA闭合或仍是唯一权威的工件；
- 身份、trace、tokenizer、geometry、容量、成本或公平A/B条件不一致。

## 2. Git与实验基线

- 工作流v2修改起点：`gzy=develop=origin/gzy=origin/develop=`
  `394fcdff171cae5cf182476964def540ace60c24`，起点工作树clean；
- 本轮策略改革以本地`gzy@d2c89d79b3586bfb496be5e4bf27c8a1ba2e4f4b`为实现起点；策略、
  回放、runner、聚焦测试和直接合同由当前checkpoint统一承载，不得把`02831a5c`继续当成
  当前代码身份；实际commit始终由Git命令核实，不在同一commit内自指预写；
- ARC-LRU v2实现为`10abfc6`，Stage 1为`b796456`，Stage 0为`72a8230`；
- 本地`AGENTS.md`和`CLAUDE.md`必须逐字一致并由`.gitignore`排除。

实际状态始终以`git status --short --branch`和`git rev-parse HEAD`为准，本文不预写尚未发生的
提交或推送。

## 3. 工作流v2

优先级改为：核心正确性底线 > 可测量性能提升 > 当前最大瓶颈 > 比赛交付 > 工程完整性。

日常上下文只强制读取本地协作规范、本文和受影响模块直接合同；设计、回放、复现、progress、
analysis、handoff和排障手册全部按任务需要进入，不再每次完整读取。

验证分为：

| 级别 | 触发 | 范围 |
|---|---|---|
| Fast | 默认开发与首轮性能证伪 | 受影响测试/最小检查；文档只做目标链接与diff |
| Candidate | 固定点超过预设收益阈值 | 重复A/B、guardrail、受影响状态机正确性与失败路径 |
| Release | 最终候选、合并检查点或对外结论 | 全套单测/静态检查及最终候选实际触及的原生资格 |

五项硬门禁不降级：代表性输出正确、真实GPU完成才算命中、公平A/B身份一致、结果绑定最小
provenance、Git/凭证/进程/破坏性操作安全。restart、fault、concurrency、partial、MLT三模式、
完整审计和全量测试只在修改面或Release阶段需要。

遥测默认`summary`；每个性能方向只长期保留baseline、best candidate、last useful failure以及
命令、环境摘要、manifest和结果JSON。其他可再生raw日志或decision trace只有在摘要、SHA和
删除目标精确闭合后才清理。analysis只保存影响决策的证据，progress只保存稳定里程碑，普通
Fast迭代不更新canonical handoff。Release正式结论的全部失败/N/A、raw和审计索引仍完整保留。

多Agent默认不使用Spark：只读、日志、测试和数值复核优先`Luna-max`；边界明确的实现型Coder
优先`Sol-high`或更高强度。平台未暴露对应模型时不静默降到Spark，由主Agent处理或明确记录
实际可用模型回退。

## 4. 当前策略校准结论

固定身份为Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`、480请求、
`1,966,080` eligible prefix tokens、16 tokens/block和455块容量。完整SHA及成本来源见
[最新校准报告](analysis/2026-08-03-policy-calibration-lru-arc-v2-belady.md)。

| 策略 | 普通命中率 | 连续前缀命中率 | 选择elapsed | 估算净节省 |
|---|---:|---:|---:|---:|
| LRU bounded | 59.4434% | 59.4434% | 0.5256 s | 71.7281 s |
| ARC-LRU v2 bounded（64） | 59.5304% | 59.4759% | 5.3581 s | 66.9352 s |
| ARC-LRU v2 full（诊断） | 57.1257% | 53.7695% | 64.3578 s | 0.9994 s |
| bounded Belady oracle | 60.6071% | 60.5493% | 2.6559 s | 70.9421 s |

v2 bounded相对LRU只多`640`个连续命中tokens，选择elapsed多`4.8325 s`，估算净节省低
`4.7929 s / 6.682%`，因此calibration No-Go，不进入heldout或原生A/B。历史字段
`decision_cpu_ns`实际是`perf_counter_ns`测得的选择区间墙钟elapsed，不是进程CPU时间。

## 5. 当前证据边界

仍未完成：

- current-SAVER native reference snapshot及逐decision 100%重现；
- PACE生产active-request sharing信号的原生收益，以及逻辑回放未覆盖的全access策略开销；
- 新候选同时在calibration和固定heldout超过LRU；
- 新策略原生A/B；
- 正式KV物理命中、平均访问延迟、有效上下文、SLO goodput和系统开销；
- 容量、完整消融、多模型、多KV group和多GPU/TP/PP矩阵；
- 在线压缩及真实crash-phase/orphan reconciliation。

因此正式性能仍为No-Go。工作流v2减少的是无关验证和重复留证，不改变上述事实，也不允许用
更少证据提高claim等级。

## 6. 恢复入口

1. 本文；
2. 受影响模块源码、测试和直接合同；
3. 架构任务看[设计](design.md)，策略任务看[策略合同](policy-contract.md)与
   [回放合同](policy-replay-contract.md)；
4. 准备运行时看[复现](reproduction.md)和[实验指南](../experiments/EXPERIMENT_GUIDE.md)；
5. 历史证据按[analysis索引](analysis/README.md)、[progress索引](progress/README.md)和
   [canonical handoff](../handoff/gzy/README.md)按需进入。
