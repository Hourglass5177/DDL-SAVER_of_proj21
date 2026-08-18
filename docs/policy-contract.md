# 策略接口

正式 SAVER 只保留 LRU 与 reuse-prefix 两个专家，由每个 tier 独立的 Regret2 仲裁。

## 输入与动作

策略只接收当前可见事实：vLLM 不透明内容键、完整 KV group、逻辑 prefix 位置、LRU 顺序、
ref/protected 状态、tier residency、真实 store/load 成本和缓存压力。未观测信号为 `None`；不得使用
phase、scenario、tenant、未来访问、物理 slot ID 或 allocator resident 全表。

CPU/SSD 输出为有序的完整 group 动作：

- `keep`：保留当前 tier；
- `demote`：CPU→SSD；
- `drop`：允许重算；
- `promote`：已有完整 backing 时请求提升。

allocator 和 manager 执行动作，策略不直接修改 payload、catalog、ref count 或异步任务。GPU 只在
vLLM 原生 hook 给出的有界 victim 集合内排序；CPU/SSD 可通过增量 resident index 选择完整合法 group。

## 两个专家

- LRU 按 vLLM 当前可逐出顺序形成计划，是平局和无可信优势时的默认动作。
- reuse-prefix 从同 tier 的完整合法 resident 集合生成 prefix-closure 计划，优先避免留下无法形成连续
  物理前缀的后缀碎片。

resident index 只记录逻辑 key、完整 group、tier 和 LRU/value 排序，不拥有物理 slot。两个专家只有在
形成相同释放单位、完整且可立即终结的计划时才进入选择。manager 回传的实际应用 group 必须与选择闭合。

## 反馈与仲裁

正式语义为 `continuous_prefix_v1`。主损失是动作导致的连续物理前缀截断位置，真实恢复成本只在主损失
相同时作为次级信号。每个 tier 独立维护 LRU 相对 reuse-prefix 的 paired advantage；只有同 tier、双 owner
且 clean 的合法样本提交差值。优势按真实反馈老化，仲裁使用平滑加权轮转，平局选择 LRU。

exact-applied 后建立 provisional action；action request clean 后生效，abort/rollback 删除。其他 request
的完整访问产生事实反馈，feedback request clean 才提交，abort 则 rearm。未应用选择不登记 eviction，
完整 ready/load 后才登记 recall。恢复成本缺失或逻辑世代失配时不制造零损失。

## Prefix closure 与所有权边界

prefix-closure index 只提交 clean、逻辑位置从 0 连续且 KV group 完整的请求。GPU、CPU、SSD 均从完整
合法候选构造计划；ready 必须来自物理完成事件。同一 key 有多个 GPU 副本时，只有最后一个副本逐出后
才发布 absent。

SAVER 只选择动作并接收实际应用结果。vLLM 始终拥有 allocator、ref count、free queue 和物理槽生命周期；
SSD 与 promotion 的数据面约束见[设计文档](design.md)。
