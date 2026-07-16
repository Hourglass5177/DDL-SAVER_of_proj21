# Prefix恢复与真实重算成本阶段

本阶段把4096并发恢复从“旧单owner门禁下完全没有SSD promotion”推进到完整prefix原子CPU
预留、三重预算约束的有界多owner和请求级真实成本准入。核心实现提交为`a197db8`，正式
同context校准和raw metrics同盘发布修复为`b1eaaa7`。

已完成：

- scheduler step末尾一次性预留完整prefix，partial allocation全部回滚；
- 恢复期间pin住已有和新恢复CPU块，直到GPU load取得常规引用；
- owner数、SSD read job和活跃prefix CPU并集共同限制并发，超时fail-open；
- native/no-APC、同context、单并发低负载cold prefill中位数作为正式重算画像；
- SSD load成功EWMA按block归一，请求级聚合后与可恢复tokens重算成本比较；
- 同盘raw metrics直接move，避免高压运行收尾产生双倍磁盘占用。

验证结果：本地319项单测通过，云端聚焦56项通过；Qwen3-4B原生4096严格功能门禁在SSD
8 GiB时exact且demote/promote为1996/8。clean提交`b1eaaa7`的4096成本校准为296.3 ms /
4096 tokens；固定2 RPS诊断发生119 blocks SSD promotion和28432 physical external-hit
tokens，但吞吐仅1.299 RPS、goodput 0.081 RPS、SLO率6.25%。

因此本阶段解决的是prefix恢复正确性、并发上界和成本输入，不是性能达标。下一阶段P0是
prefix/request级store/backing成本准入、sticky决策有界升级和后台D2H/SSD write预算。
完整证据和限制见
[`docs/analysis/2026-07-17-prefix-reservation-and-recompute-cost.md`](../analysis/2026-07-17-prefix-reservation-and-recompute-cost.md)。

