# ARC-LRU有界窗口v2

## 阶段结论

旧ARC full/bounded校准显示“全局LRU候选约束 + ARC历史偏好”值得继续研究，但旧bounded实现
会读取窗口外逐对象状态。当前阶段已用新ID`arc-lru-window.v2`完成合同合规实现：当前
victim只由候选窗口和已提交目标决定，选择复杂度为`O(window)`；反馈、fallback和失败插入
具有事件级事务语义。

同时新增source-first的full/bounded窗口分析器，从canonical access和逐行decision trace
重建resident、候选和命中，拒绝伪造evaluation汇总。跨mode比较始终只作诊断，不获得成本
或原生资格。

## 验证

```text
两个相关测试文件：103 passed
tests/test_saver --collect-only：严格200项
tests/test_saver全集：200 passed
module boundaries、repository hygiene、compileall、CLI help、git diff --check：passed
独立architect/tester/design：NO-BLOCK
```

2026-08-03在clean `02831a5`上完成canonical calibration的bounded v2两遍确定性回放：
两遍`decision_semantic_sha256=ab6d3bed...45952`，fallback均为0，overall、五阶段和六场景
source重算逐字一致。普通命中率`59.5304%`、连续前缀命中率`59.4759%`，与旧v1 bounded
逐字相同，因此没有命中收益。旧v1与v2仍有`9,162 / 49,274`次victim不同；v2两次离线
选择区间总计时平均`5.616 s`，较旧v1单次`52.261 s`低`89.25%`，但这不是原生vLLM性能。

本轮没有cost profile、heldout、native snapshot或原生A/B。旧v1窗口收益不能作为v2成绩。
详细证据见[实现与审计](../analysis/2026-08-02-arc-lru-window-v2.md)和
[云端确定性复验](../analysis/2026-08-03-arc-lru-window-v2-cloud-repeat.md)。

## 下一步

当前冻结两遍云端逻辑工件。下一步先补与当前身份绑定的raw cost samples和安全磁盘余量，
再在同一commit/trace下比较LRU、v2 bounded、v2 full诊断和bounded Belady；通过后才进入
固定heldout。任何隐藏状态越界、复杂度增长、语义不稳定、source/cost对账或资格门禁失败
立即停止，生产策略和原生A/B继续冻结。
