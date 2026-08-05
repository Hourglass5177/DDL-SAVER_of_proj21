# 007 Policy-workload与Ghost证据门控Candidate

## 阶段目标

旧canonical trace容量压力很高，但即使full-resident未来oracle相对LRU也只有`+2.788900 pp`连续
prefix空间，49,381次LRU淘汰中只有104次召回影响请求首缺口。继续改淘汰公式无法证明在线学习
潜力，因此本阶段先把workload生成、headroom、策略Signal和原生benchmark解耦，再在高压力且有
可行动复用的固定suite上验证结构改革。

## 稳定交付

- `experiments/workload_generation/`提供纯content/parent-chain IR、lookup-hash与canonical同源物化、
  manifest/quality合同和summary CLI。
- `policy-workload.v1`冻结8点：低压稳定、高压热点/冷扫描、多租户突变与recall、渐变漂移、RAG
  长文档、增长对话、Agent工具分支、同对话模型切换。
- headroom v2同时报告LRU、ordinary bounded/full和严格64物理窗口的prefix future control；它只作
  贪心控制，不冒充数学上界。
- workload与policy分别拥有输入IR/资源合同和候选窗口/因果状态；phase/scenario/tenant只用于事后
  切片，不进入策略。
- analysis-only runner支持mixed block bytes，模型切换按namespace隔离并按共享bytes容量竞争。

## 策略结论

无门控`ghost-chain-survival.v1`在8点总连续prefix比LRU多`167,680 tokens`，但增长对话
`-2,512 / -2.303404 pp`，按预登记单点guardrail No-Go。根因是该点只有3次Ghost召回，策略却在
424次decision中421次偏离LRU。

独立`ghost-chain-survival-evidence-gated-takeover.v1`新增事务化Ghost接管证据：完成链的成功
recalled/evicted physical blocks快慢EWMA达到`1/64`才允许chain heat接管64块窗口，否则硬LRU。
它不使用未来、phase、scenario、tenant或request ID，选择仍为`O(window)`，状态有界。

在clean `c1238231`、WSL2、CPU0、`PYTHONHASHSEED=0`上，8点LRU/headroom各重跑一次，随后候选
各运行一次，无自动重试：

- LRU连续prefix：`609,984 / 1,557,248 = 39.170639%`；
- 候选连续prefix：`771,744 / 49.558195%`；
- 增益：`+161,760 tokens / +10.387555 pp`；
- 八点全部非负，增长对话与LRU逐字一致，两个Agent点均为正；
- calibration外部逻辑净代理相对LRU增加`2.119182 s`；
- candidate/comparable-LRU decision P95为`1.076046x`，fallback为0，状态有界。

阶段结论为**Candidate Go**。完整数字和SHA见
[Candidate Fast报告](../analysis/2026-08-06-ghost-chain-survival-evidence-gated-takeover.md)。

## 证据边界与下一阶段

上述结果使用synthetic chunk identity、逻辑回放和外部成本代理，不是原生GPU命中、有效上下文、
吞吐、goodput或延迟证据。候选尚未接production adapter，也没有独立heldout。

下一阶段须单独书面Go，并在“独立heldout泛化”或“公平原生高压固定点”中只选一个最短验证。
已有8点LRU、trace、quality和成本画像继续继承，不重复测试，不扫seed/rate/capacity矩阵。
