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

随后在同一commit、访问流、容量和geometry下补齐原生动作成本画像，并分别两遍运行LRU、
v2 bounded、v2 full诊断和bounded Belady。v2 bounded连续前缀命中相对LRU仅
`+640 tokens`（`+0.0326 pp`），选择区间累计耗时却多`4.8325 s`；估算净节省
`66.9352 s`，比LRU的`71.7281 s`低`6.682%`。因此calibration成本门禁No-Go，不进入
heldout或原生A/B。

v2 bounded相对full的连续前缀命中高`5.7064 pp`，且选择区间少约`59.000 s`；这只说明
本次prefix-chain跨模式诊断中bounded的命中和选择elapsed均优于full。bounded Belady相对
v2的continuous观测差为`+1.0734 pp`，不是硬上界；可证明的ordinary命中上界差为
`22,240 tokens / 1.1312 pp`。详细证据见[实现与审计](../analysis/2026-08-02-arc-lru-window-v2.md)、
[云端确定性复验](../analysis/2026-08-03-arc-lru-window-v2-cloud-repeat.md)和
[四策略校准对比](../analysis/2026-08-03-policy-calibration-lru-arc-v2-belady.md)。

## 下一步

当前冻结校准证据，v2 bounded路线不追加heldout或原生A/B。若获得新的明确Go，下一结构
候选应在64块LRU窗口内同时降低选择成本并提高连续前缀命中；必须先在同一calibration同时
超过LRU的连续前缀命中和估算净节省，才允许进入固定heldout。生产策略、goodput、容量搜索、
完整消融和最终矩阵继续冻结。
