# 策略接口

正式 arm 只有 `lru`、`regret2_two`、`regret2_three`。旧 `chain`、offline replay 与 competition runner
已废弃并从活跃实现删除；历史只通过 Git 追溯。

策略输入只包含当前可见事实：vLLM 不透明内容键、完整 KV group、逻辑 prefix 位置、LRU 顺序、
ref/protected 状态、tier residency、真实 store/load 成本和缓存压力。未观测值为 `None`。

CPU/SSD策略输出是有序的完整 group 动作：

- `keep`：保留当前 tier；
- `demote`：CPU→SSD；
- `drop`：允许重算；
- `promote`：已有完整 backing 时请求提升。

allocator 和 manager 执行动作。只有候选已从policy map移除后才改变策略状态：未应用的选择不登记 eviction；
完整 ready/load 后才反馈 recall；clean request finish 提交事务，abort/rollback 丢弃。

当前vLLM CPU allocator随后把该`BlockStatus`追加到free list；这条追加路径不失败。上述闭环描述的是策略
所有权边界，不把它夸大为独立的物理allocator成功回执。

`regret2_two` 为每个 tier 维护 LRU 与 reuse-prefix 两个专家。策略拥有增量 resident index，但 index 只记录逻辑内容、
完整 group、LRU/value 优先级和 tier，不记录物理 slot 或 block ID。两个专家只有形成相同释放单位的完整终态计划时才进入
选择；manager 返回的实际应用逻辑 group 必须与选择闭合。exact applied 后立即建立 provisional action；action request
clean 才允许提交、abort 删除动作。其他 request 的完整 access 形成 factual 或动作时 fallback counterfactual，feedback
request clean 提交、abort rearm。恢复成本相对 recompute 归一化，缺失成本和逻辑重计算世代失配只 censor，不写成零损失。
CPU/SSD可以越过最旧64项选择完整group；GPU仍只在vLLM原生hook给出的有界victim集合内排序。

LRU 与 reuse-prefix 两个 baseline 都能形成完整、exact-unit、当前合法计划时才进入 Regret2 仲裁。若并发
source-slot/promotion pin 使其中一个暂不可行，但另一个仍完整合法，则确定性执行唯一合法计划且不创建学习 token；
只有两个都不可行时才返回无计划。该 fallback 不放宽 ref-count、protected、backing 或完整 group legality。

`regret2_three` 沿用上述合同并登记 `expected_recovery_cost` 第三专家；第三专家只能在 vLLM 提供的有界 GPU
victim window 内参与选择。该注册不等于性能收益，正式云端 8+2 矩阵尚未运行。

`expected_recovery_cost` 有 `shadow`、`plan_only`、`online`、`direct` 四种显式模式。`shadow` 保留完整
clean/abort ledger，只评价不接管；`online` 只在成熟且非深层压力状态下参与 GPU 选择，并不得接管 CPU
last-copy 或绕过 placement legality；`direct` 仅用于诊断。普通 CPU promotion 必须先选择全局 backing-safe
完整组；实验性 destructive promotion 默认关闭，启用时也只能删除完整、未引用、未保护且 cold one-shot 的组。

online 接管阈值前的 ERC 样本使用独立 shadow action、candidate index、event lane、容量和序列。它与 live
二专家事务共享同一个 exact-applied 事实，但不得参与 live supersession，不得阻塞 live feedback，不得淘汰或
占满 live ledger，也不得修改基础二专家 score、选择计数和 paired budget。shadow 容量不足时只丢弃该样本。

策略不得使用 phase、scenario、tenant、未来访问、物理 slot ID 或 resident 全表扫描；不得直接修改
payload、SSD catalog、ref count 或异步任务状态。

默认 prefix-closure `off` 时，`lru` 不注册 GPU APC hook。显式 `shadow` 可为三种模式注册
adapter-only observation/readiness 回调，但这些回调不得调用 `begin_request/_observe_order/touch` 等 live
feedback，也不得改变 admission、victim、placement takeover 或专家状态。`regret2_two` 与 `regret2_three` 仅在
`expected_kv_groups == 1`时注册锁定vLLM补丁提供的 live admission/victim hook；hybrid模型保持原生
victim路径，且 `regret2_three` 的第三专家仍受有界 victim window 限制。vLLM仍拥有 allocator、ref count 与 slot 生命周期，策略仅在原生候选集合内选择
keep/demote/drop并接收实际应用结果。

prefix-closure index 只提交 clean、逻辑位置从 0 连续、KV group 完整的请求。ready 状态必须来自物理完成
事件；同一 key 有多个 GPU 物理副本时只在最后一个副本逐出后发布 absent。所有有界 metadata overflow
都将相关 tier 标为 unknown，并保持不可用直到显式 reset/repopulate；unavailable 值不得进入数值评分。
