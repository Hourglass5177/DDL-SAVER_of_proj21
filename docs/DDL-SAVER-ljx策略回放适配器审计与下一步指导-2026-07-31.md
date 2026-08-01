# DDL-SAVER ljx策略回放适配器审计与下一步指导

日期：2026-07-31  
审计对象：`ljx/policy-replay-adapters`  
审计提交：`796fd10b2dbe2bfd03ce8773b7eeced8f1b83732`  
开发基线：`origin/gzy@9ecc76ad1c76b9c318cd9222c9f6201950efb127`  
结论等级：**REQUEST CHANGES**

## 1. 给ljx的结论摘要

本轮交付的总体方向正确：

- SIEVE、byte-aware ARC和value-density均通过冻结的离线策略接口实现；
- 没有修改生产默认策略、SSD、payload、allocator、ref count、promotion或异步状态；
- 普通策略没有读取oracle、future或analysis-only字段；
- 当前三种adapter确实是相互独立的实现，不存在SIEVE和value-density错误共用同一策略类的接线问题；
- value-density v2在完整Qwen3-4B离线bounded访问流上相对LRU增加373个逻辑块命中，该结果已被独立复跑。

但是，当前分支还不适合直接合并：

1. 截图中的value-density v1已经被v2替代，但v1源码和原始decision trace没有保留，历史结果无法完整复现；
2. 云端运行没有绑定clean commit，报告也缺少完整命令和精确容量字节数；
3. 报告中的测试数量、策略版本和部分实验身份存在明确错误；
4. ARC存在反馈提交边界问题，SIEVE bounded语义与工作计划文字冲突；
5. v2的0.3035个百分点命中增益尚未扣除约8倍的策略决策开销，也没有真实cost profile；
6. v2参数是在观察同一访问流上的v1失败后设计并继续在该访问流上验证，存在过拟合风险。

因此当前正确定位是：

> `lhd-inspired-value-density.v2`可以保留为下一轮离线候选；SIEVE和ARC保留为基线。所有策略暂时均不得进入生产默认，也不得形成TTFT、吞吐、有效上下文或GPU/SSD收益结论。

## 2. 已独立复核的事实

### 2.1 代码和环境身份

- 远端分支tip：`796fd10b2dbe2bfd03ce8773b7eeced8f1b83732`
- merge-base：`9ecc76ad1c76b9c318cd9222c9f6201950efb127`
- 云端Python：3.12.13
- 输入access SHA256：
  `422ace7f2188d8f088d3f26430aa3b6a710361afba48461208a3034be25a688b`
- oracle SHA256：
  `68b68baca87f904d98b73733f5fd535937eab7aff6ddbd1a481cee34e92553fb`
- access/oracle合同验证：通过
- Qwen3-4B逻辑块：16 tokens，2,359,296 bytes，KV group count为1
- 完整访问流：122,880 events

云端实验工作树的Git HEAD仍停在`9ecc76a`且为dirty状态，但策略、CLI和测试文件的blob与
`796fd10`完全一致。这个状态可以解释已有结果，却不能作为今后正式运行方式。下一次运行必须
使用clean detached worktree并直接绑定`796fd10`或后续修复提交。

### 2.2 测试数量

当前新增测试文件实际包含12项测试：

```text
12 passed in 0.14s
```

当前`tests/test_saver`实际收集：

```text
212 tests collected
```

现有报告中的“10 passed / 210 passed”是明确错误，必须修正。

### 2.3 完整bounded结果复现

本次复跑使用的精确容量为455个完整逻辑块：

```text
455 × 2,359,296 = 1,073,479,680 bytes
```

注意：这比字面上的1 GiB，即1,073,741,824 bytes，少262,144 bytes。后续报告必须记录
`--capacity-bytes 1073479680`，不能只写“1 GiB”。

复跑结果：

| 策略 | Logical hits | Hit rate | Decisions | p50 | p95 | Semantic SHA |
|---|---:|---:|---:|---:|---:|---|
| LRU | 73,044 | 59.4434% | 49,381 | 11.521 us | 14.019 us | `f68c022a...` |
| Value-density v2 | 73,417 | 59.7469% | 49,008 | 97.139 us | 123.156 us | `10e688d3...` |

与LRU相比，v2：

- 多373个完整逻辑块命中；
- 多5,968个命中tokens；
- 命中率增加0.3035个百分点；
- 少373次eviction decision；
- fallback为0；
- LRU和v2的semantic SHA均与原报告精确一致。

该结果证明v2在这一个固定离线访问流和容量点上的决策语义可重复，但不能证明生产净收益。
当前v2的决策p50约为LRU的8.4倍，p95约为8.8倍。

## 3. 对原截图的解释

截图使用24个相邻请求，共6144次逻辑块访问，其中只有2054个唯一块：

```text
理论最大命中 = 6144 - 2054 = 4090
```

LRU恰好命中4090次，已经达到无限容量上界。因此该子集只能用于发现策略退化，不能用于证明
任何策略超过LRU。

截图中的各项计数在数学上自洽：

| 策略 | Hits | Misses | Decisions | 关系 |
|---|---:|---:|---:|---|
| LRU | 4090 | 2054 | 1599 | `2054 - 455 = 1599` |
| ARC | 3853 | 2291 | 1836 | `2291 - 455 = 1836` |
| SIEVE | 751 | 5393 | 4938 | `5393 - 455 = 4938` |
| Value-density v1 | 751 | 5393 | 4938 | `5393 - 455 = 4938` |

SIEVE和value-density v1虽然hits和decision数相同，但其semantic SHA不同，因此不是同一条
victim序列，也不是同一个实现。更合理的解释是：两种策略在这个连续prefix-chain形状上发生了
不同路径但相同程度的退化。

不过，该截图对应的v1代码没有独立commit，24请求decision trace也已经不在云端，只剩报告中的
semantic SHA。因此这组v1数据只能标记为“历史诊断、不可完整复现”，不能继续作为当前tip的
主结论。

## 4. 静态代码审计结果

### 4.1 SIEVE

正常full-resident路径基本符合预期：

- FIFO队列；
- 命中只设置visited bit，不移动对象；
- hand扫描时清除visited并继续；
- 只选择`EvictionContext.candidates`中的victim；
- 成功feedback后提交投影状态。

需要处理的问题：

1. bounded模式下，代码会遍历全局内部queue，读取并跳过不在candidate window中的ID，然后
   继续推进hand。虽然不会选择或修改这些窗口外对象，但与工作计划中“不得越过候选窗口访问其他
   resident”的严格文字冲突。
2. 必须明确合同：
   - 若只禁止选择和修改窗口外对象，当前实现可以保留，但文档需要改写；
   - 若连窗口外ID和相对位置都不得观察，则实现必须修改。
3. `success=False`时需要清理与本次访问有关的pending状态，避免未来接入失败feedback后污染
   下一次decision。
4. `last_scan_steps`应在成功feedback后提交，或明确其只是未提交的diagnostic字段。

不要直接修改`sieve-exact.v1`来追求Qwen命中率。若要加入新对象保护、probation或phase
适配，应使用新的策略名和`policy_id`，保留exact SIEVE作为可审计基线。

### 4.2 Byte-aware ARC

正常路径的T1/T2/B1/B2、ghost hit和按bytes调整`p`的总体方向合理。

必须修复：

- `select_victims()`在收到成功feedback前直接修改`_capacity_bytes`和`_p_bytes`；
- 如果选择随后异常或被框架fallback到LRU，ARC内部状态已经改变；
- 这违反“状态变化以成功feedback为准”的合同。

建议做法：

1. 在`select_victims()`中只计算pending projection；
2. 把新的capacity、`p`和ghost变化放入pending对象；
3. 仅在匹配的成功`evict`/`miss_insert` feedback后提交；
4. fallback、异常和`success=False`统一丢弃pending projection；
5. 增加异常、fallback、失败feedback和下一次decision不受污染的回归测试。

当前Qwen和synthetic访问流均为等长块，因此没有验证byte-aware ARC相对普通ARC的核心价值。
后续若保留该策略，必须加入非等长对象测试。

### 4.3 Value-density v2

正确点：

- 没有oracle或未来字段泄漏；
- 历史有界；
- 逆立方衰减只使用已经发生的访问；
- cost profile缺失时保持`None`，没有伪造为0；
- 当前固定trace上的victim语义可重复。

需要改进：

1. 无cost路径将所有`candidate_scores`写成`null`，但实际按decayed frequency排序，审计者
   无法从decision trace解释候选排序。
2. 应输出实际decayed frequency或确定性rank；未知的是成本值，不是历史排序值。
3. 当前逆立方指数是在看到v1退化后选定，又在同一访问流上评价，必须用held-out访问流验证。
4. 当前真实Qwen没有cost profile，所以测试的是“衰减频次+recency”，还不是完整的
   value-density收益。

性能优化建议：

- 当前大多数decision只需淘汰一个等长块，优先评估线性`min()`，避免为所有候选构建heap；
- 每个候选的age、衰减分数只计算一次；
- diagnostic state digest和完整候选score输出不能进入未来生产热路径；
- 缓存不随decision变化的常量；
- 优化必须保持逐decision victim、score/rank、reason和fallback完全一致；
- 优化后重新生成semantic SHA，不得只比较最终hit数。

## 5. 当前测试缺口

请至少补充以下测试：

### SIEVE

- bounded模式对窗口外ID的合同语义；
- hand跨越窗口外ID后的确定victim；
- `success=False`后pending状态清理；
- fallback后hand/visited状态与实际victim一致；
- 明确证明SIEVE和value-density在合法序列上选择不同victim。

### ARC

- `select_victims()`后、feedback前不修改已提交状态；
- policy异常及LRU fallback后状态回滚；
- `success=False`后pending access和ghost hit清理；
- 多victim和非等长对象；
- bounded理想victim不在窗口时的确定行为。

### Value-density

- 无cost路径输出decayed frequency或rank；
- 衰减指数变化的确定性；
- history达到上限后的排序正确性；
- 有/无cost路径的逐候选排序；
- 优化前后victim和score逐decision一致。

### CLI和公共合同

- 三种adapter通过CLI运行`logical_production_bounded`；
- 精确`capacity_bytes`进入结果身份；
- 同输入、同容量、同代码生成相同semantic SHA；
- literal 1 GiB与455块容量必须生成不同semantic SHA；
- 测试报告从实际collection结果生成，不再手写“10/210”。

## 6. 下一轮实验设计

### 6.1 先冻结训练与验证边界

不得继续在同一个完整trace上看结果、调指数、再把同一trace当最终验证。

建议至少划分：

- development：用于选择衰减指数和算法结构；
- held-out scenario或phase：只在参数冻结后运行；
- final fixed trace：只用于最终候选比较。

必须报告逐scenario和逐phase结果，不能只给总命中率。需要检查是否存在某些场景提升、另一些场景
严重回归但在汇总中被抵消。

### 6.2 不再用24请求子集评选策略

该子集上LRU已经达到理论上界，只保留为“退化回归测试”。策略排名应使用：

- 完整固定访问流；
- 不同但预先冻结的held-out访问流；
- 在明确新Go后才增加容量点，禁止边看结果边挑容量。

### 6.3 评价净价值而非只看hit

下一轮至少同时报告：

- logical hits和hit tokens；
- 相对LRU增加的连续eligible reuse tokens；
- eviction decision数量；
- decision CPU总开销、p50、p95；
- observed recompute cost；
- 估计saved compute；
- `saved compute - extra policy CPU`的净值；
- 每个场景的收益/回归。

在真实recompute cost profile到位前，373次额外命中不足以证明v2值得进入生产。

## 7. ljx下一步任务优先级

### P0：证据和文档修复

- [ ] 修正12/212测试计数；
- [ ] 所有文档统一使用value-density v2；
- [ ] 把v1表标为历史、不可完整复现；
- [ ] 报告写入精确`capacity_bytes=1073479680`；
- [ ] 保存完整运行命令、Python/依赖、commit、dirty状态和输入输出SHA；
- [ ] 将云端工件登记到canonical handoff；
- [ ] 后续只在clean commit worktree运行。

### P1：代码和回归测试

- [ ] 修复ARC反馈前写状态；
- [ ] 明确并冻结SIEVE bounded合同；
- [ ] 清理SIEVE/ARC失败feedback的pending状态；
- [ ] 给无cost v2输出真实排序证据；
- [ ] 增加CLI bounded及失败路径测试；
- [ ] 完成相关测试、SAVER全集及基础静态检查。

### P2：v2性能优化

- [ ] 在不改变victim语义的前提下降低选择开销；
- [ ] 逐decision比较优化前后victim、score、reason、fallback；
- [ ] 记录新的semantic SHA；
- [ ] 目标不是只降低p50，而是证明额外策略成本低于saved compute。

### P3：held-out离线验证

- [ ] 冻结参数后运行held-out访问流；
- [ ] 提供逐scenario/phase结果；
- [ ] 与LRU、ARC、SIEVE和Belady上界同输入比较；
- [ ] 加入真实cost profile；
- [ ] 未通过净价值门槛则停止，不进入原生A/B。

## 8. 提交和交付要求

不要再次把代码、测试、实验和大段文档压成一个提交。建议拆分为：

1. `fix(policy-replay): commit ARC state only after feedback`
2. `fix(policy-replay): align bounded SIEVE contract`
3. `test(policy-replay): cover failure rollback and bounded CLI`
4. `perf(policy-replay): reduce value-density selection overhead`
5. `docs(policy-replay): repair replay evidence and provenance`

每次交付请附：

```text
commit:
parent:
worktree clean:
Python:
input access SHA:
capacity bytes:
replay mode:
policy ID:
exact command:
test collection:
test result:
decision semantic SHA:
decision trace SHA:
known limitations:
```

## 9. 当前禁止的结论

在current-SAVER reference snapshot、physical reconciliation、真实cost profile和原生A/B闭合前，
不得声称：

- v2提升了SAVER external hit；
- v2提升了GPU恢复命中；
- v2改善TTFT或E2E；
- v2提升吞吐或goodput；
- v2扩大有效上下文；
- SIEVE或ARC已经适合生产；
- 离线logical hit等于物理缓存收益。

## 10. 最终验收标准

ljx下一批工作只有同时满足以下条件才建议重新审计：

1. P0证据问题全部修复；
2. ARC和SIEVE合同问题有代码与测试闭环；
3. v2决策证据可解释；
4. clean commit下同输入复跑semantic SHA稳定；
5. held-out访问流仍优于LRU；
6. 真实cost profile证明净saved compute为正；
7. 没有oracle泄漏、fallback掩盖或文档/代码身份漂移。

在此之前，建议保留`lhd-inspired-value-density.v2`为离线研究候选，不合入生产策略路径。
