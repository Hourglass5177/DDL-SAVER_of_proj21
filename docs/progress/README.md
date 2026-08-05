# 阶段报告索引

`docs/progress/`只保存适合队友、老师和评审阅读的稳定阶段结论。细粒度命令与工件进入唯一
当前handoff，动态状态进入`docs/current-status.md`。2026-07-24先将27份碎片报告压缩为
四份主题报告，后续新增Stage 1、ARC-LRU v2和policy-workload结构Candidate三份稳定阶段；逐字
旧版仍可从Git历史读取。

| 阶段 | 内容 | 当前作用 |
|---|---|---|
| [001 基础研究与旧主线演进](001-foundation-and-legacy-evolution.md) | 模拟器、旧connector、packed/MLT探索和错误教训 | 解释为什么退休第二套数据面 |
| [002 策略、指标与原生校准](002-policy-metrics-and-native-calibration.md) | 策略合同、四项指标、资源与公平性合同 | 稳定方法论 |
| [003 数据面提优与benchmark治理](003-data-path-performance-and-benchmark.md) | canonical数据面、prefix预留、I/O预算、trace与调度 | 当前结构性设计依据 |
| [004 主数据面收敛与promotion闭环](004-main-dataplane-closeout.md) | legacy退休、原生资格、30秒修复、online/LRU配对 | 主数据面稳定收口依据 |
| [005 策略回放Stage 1](005-policy-replay-stage1.md) | 连续prefix/net评估、heldout、策略adapter及native reference | 策略回放Stage 1基础合同 |
| [006 ARC-LRU有界窗口v2](006-arc-lru-window-v2.md) | 合同合规ARC窗口策略、事件事务及source-first窗口分析 | bounded命中微升但净节省低LRU 6.682%；calibration No-Go |
| [007 Policy-workload与Ghost证据门控Candidate](007-policy-workload-and-evidence-gated-candidate.md) | 8点适应性suite、headroom v2、Ghost证据门控与逻辑Fast | 八点无退化、连续prefix `+10.387555 pp`；Candidate Go，尚无原生资格 |

## 使用规则

- 先读[当前状态](../current-status.md)，再按需读阶段报告。
- 阶段报告中的运行事实仍绑定报告列出的代码提交，不能自动外推到HEAD。
- 被撤销或取代的旧性能数字不进入README、答辩或最终图表。
- 新阶段只有在形成可复核、可长期复用的结论时才新增文件；零碎进度更新当前handoff。
