# ARC-LRU有界窗口v2实现与审计

> 实现冻结检查点。后续确定性复验和成本校准见8月3日两份报告；本文中的“下一步先上云”
> 已完成，不再是当前任务。现状见[当前状态](../current-status.md)。

## 结论

2026-08-01的full/bounded校准结果证明旧混合路径在固定prefix-chain负载上存在研究价值，
但旧bounded ARC会让窗口外逐对象状态影响当前victim，不能作为合同合规结果。当前实现以
新稳定ID`arc-lru-window.v2`修复该问题，并补齐可复核的窗口对比生成器；本地代码、合同和
回归已经闭合，独立架构、测试和文档复审均为`NO-BLOCK`。

这不继承旧实验的`+5.7064`个百分点连续前缀命中提升，也不形成新的Qwen、GPU、吞吐、
有效上下文或原生性能证据。旧结果只保留为诊断基线；新语义必须重新生成逻辑工件后才能
评价。

## 新策略语义

- `arc`和`arc-lru-window`均解析为`arc-lru-window.v2`；
- `arc-byte-aware.v1`保留原有full/bounded行为，只用于复核历史工件；
- bounded决策只单遍分类`EvictionContext.candidates`，按窗口的LRU顺序形成局部T1/T2分区，
  victim选择和state digest不枚举窗口外resident或ghost身份；
- 本次victim只使用已经由成功反馈提交的`p_bytes`。incoming ghost根据B1/B2增量字节计数
  计算的目标只作为pending状态，在本次insert成功后提交给下一次决策；
- T1/T2/B1/B2字节、计数和fingerprint在反馈阶段增量维护，bounded选择时间与临时空间为
  `O(window)`；full模式保留为完整ARC诊断，不代表在线复杂度；
- 首选局部分区没有候选时正常切换到另一分区，reason使用
  `visible_partition_switch`，不计作框架错误fallback。

## 反馈与回退

eviction projection、insert projection和LRU fallback marker全部绑定`event_seq`。迟到、重复、
串线和部分feedback不会提交其他事件的状态。精确eviction成功后，真实被删除的resident立即
进入对应ghost；`p`和incoming学习只在insert成功后提交。insert失败保留已经发生的淘汰，
但不插入incoming、不提交暂态`p`。

策略异常或返回非法/不足victim时，回放框架按候选LRU顺序确定性回退。v2只同步真实victim
删除，不把fallback victim写入ghost、不提交ghost recall或`p`，incoming按冷T1插入。

## source-first窗口分析

新增：

- `saver.policy-window-analysis.v1`；
- `saver.policy-window-comparison.v1`；
- `python -m experiments.policy_replay compare-windows`；
- 两类工件的独立`validate`入口。

生成器从canonical access stream重建两侧resident、required bytes、完整candidate context、
普通命中和从token 0开始的连续前缀命中。两份decision trace逐行读取，每行必须是canonical
JSONL并通过完整decision validator；run、evaluation、access、manifest、trace/layout、
geometry、策略config、文件SHA和语义SHA均闭合。evaluation中的overall/phase/scenario命中
必须与原始访问/决策重算逐字一致，不能靠修改汇总数字伪造窗口收益。

该命令不接收raw cost samples，因此固定`cost_available=false`；full/bounded属于跨mode诊断，
固定`native_claim_eligible=false`。access stream沿用现有完整加载器，数GB级decision trace
才是本命令明确保证不整体载入内存的对象。

## 回归证据

测试覆盖：

- 窗口外T1/T2身份和顺序变化不改变同一窗口victim或digest；
- B1/B2比例只影响成功插入后的下一状态，不改变当前bounded victim；
- guarded容器证明bounded选择不枚举完整T1/T2/B1/B2；
- exact/failure/partial、迟到、重复和错误event反馈事务；
- 策略异常及非法选择的真实回放LRU fallback；
- bounded/full正向回放、重复语义SHA、LRU和Belady不回归；
- canonical window报告、CLI、decision篡改、evaluation命中篡改和schema闭合。

最终本地证据：

```text
两个相关测试文件：103 passed
tests/test_saver --collect-only：严格200项
tests/test_saver全集：200 passed
module boundaries：passed
repository hygiene：passed
compileall：passed
compare-windows --help：passed
git diff --check：passed
独立architect/tester/design复审：NO-BLOCK
```

## 下一步与停止条件

当前唯一任务是提交并冻结本地实现，不上云、不重跑旧`e1034f0`重型full/bounded实验。后续
只有收到明确实验Go，才按同一canonical calibration和新v2语义运行bounded两次确定性repeat，
先确认fallback为0和语义SHA一致，再加载cost profile比较LRU/Belady；通过后才允许固定
heldout。原生snapshot、生产adapter和vLLM A/B仍按Stage 1门禁冻结。

出现隐藏状态改变当前victim、扫描量随完整resident/ghost增长、语义SHA不一致、source重算
不闭合、fallback非零、身份/cost漂移或旧数字被冒充为v2成绩时立即停止。
