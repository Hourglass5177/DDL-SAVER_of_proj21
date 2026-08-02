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

没有运行云端、Qwen正式物化、cost比较、heldout、native snapshot或原生A/B。旧v1窗口实验
数字不能作为v2成绩。详细证据见
[实现与审计](../analysis/2026-08-02-arc-lru-window-v2.md)。

## 下一步

当前冻结本地证据。后续明确Go后，先在canonical calibration对v2 bounded做两次确定性
repeat并要求fallback为0，再加载同一cost profile比较LRU和bounded Belady；通过后才进入
固定heldout。任何隐藏状态越界、复杂度增长、语义不稳定、source对账或资格门禁失败立即
停止，生产策略和原生A/B继续冻结。
