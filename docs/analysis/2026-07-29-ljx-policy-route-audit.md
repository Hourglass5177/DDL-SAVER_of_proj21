# ljx策略新路线审计报告

> 历史提案与设计溯源。Stage 0/1及ARC-LRU v2已经后续实现，本文中的“当前路线/下一步”只
> 代表2026-07-29检查点；现状以[当前状态](../current-status.md)和
> [最新校准报告](2026-08-03-policy-calibration-lru-arc-v2-belady.md)为准。

日期：2026-07-29
审计范围：DDL-SAVER当前`gzy`代码、策略合同、480×4096 online/LRU原始证据，以及
SIEVE、TinyLFU、LHD、LeCaR、CACHEUS、LRB等相关论文与实现思路。

## 1. 审计结论

这份方案大方向正确，结论为：

> 有条件采纳，方向评级A-，实验与生产仍为No-Go。

最值得立即推进的是：

> 先建立可信的策略离线回放与Belady上界，再比较LRU、ARC、当前SAVER、精确SIEVE和
> 成本密度；不要现在就改生产默认值，也不要直接上expert mixer。

方案约70%可以原样保留，30%需要纠正，否则容易得到漂亮但无效的离线结果。

## 2. 当前代码的真实情况

当前实际上有两套不同的在线学习逻辑。

### 2.1 CPU victim驱逐

```text
SAVERAdvisoryCachePolicy
        ↓
SAVEREvictionEngine
```

使用八维特征、Ghost feedback和乘法权重更新。真正的调用入口位于：

- `src/integration/vllm/offloading/policy.py`
- `src/saver/engine/eviction.py`

### 2.2 store/load/backing决策

```text
SAVERPolicyEngine
        ↓
SAVERAdmissionPolicy
```

使用reuse logistic、成本和action outcome，代码位于：

- `src/saver/runtime/policy_engine.py`
- `src/saver/runtime/admission.py`

这两者不能混为一谈。替换八维驱逐评分，只会改变CPU victim顺序，不会自动解决SSD
backing、promotion、load utility或GPU恢复问题。

另外：

- 当前活跃实现只有`saver/lru/arc`。
- 主线没有SIEVE、W-TinyLFU、LHD、Belady或可用的离线策略模拟器。
- `experiments/replay_adaptive_trace.py`是HTTP请求重放器，不是缓存策略模拟器。
- archive中的旧SIEVE已退休，而且其中一个实现会在命中时`move_to_end`，不符合SIEVE
  原论文“命中只置visited bit、不移动对象”的语义，不能恢复复用。
- ARC已是现有基线，ljx的列表遗漏了它；但ARC走不同生产路径且不支持deferred SSD，
  原生比较需要单独标注。

## 3. 对ljx各项建议的逐项评价

| 建议 | 审计判断 | 修订意见 |
|---|---|---|
| LRU基线 | 完全采纳 | 必须首先做到与真实LRU逐决策重现 |
| SIEVE | 强烈采纳 | 当前最适合的低复杂度新基线 |
| W-TinyLFU | 有条件采纳 | 它包含admission，不能和纯victim排序混为一组 |
| 简化LHD | 采纳思路 | 应命名为LHD-inspired value density |
| 当前SAVER | 必须保留 | 才能判断现有在线学习究竟损失在哪里 |
| ARC | 应补入 | 离线基线可用，原生路径需区别对待 |
| Belady | 强烈采纳 | 只能作为离线上界，且要定义KV prefix约束 |
| expert mixer | 暂缓 | 先证明专家之间真的互补 |
| LRB | 正确地放到最后 | 当前没有足够可靠的next-use训练标签 |
| 删除completion强驱逐 | 只做隔离消融 | 目前没有证据证明它导致了线上分叉 |

### 3.1 SIEVE

这是第一候选，判断合理。

原算法只需要一个FIFO队列、一个hand和每对象一个visited bit；命中只置位，驱逐时跳过
并清除visited对象，不重排队列。论文在大量Web cache trace上证明了低miss ratio和低锁
开销，但这些结果不能直接外推为KV cache性能收益，必须在我们的480×4096 trace上验证。

论文：

- [SIEVE is Simpler than LRU](https://www.usenix.org/conference/nsdi24/presentation/zhang-yazhuo)

### 3.2 W-TinyLFU

TinyLFU原本就是admission policy：它比较新对象与victim的近期频率，决定新对象是否值得
进入缓存；W-TinyLFU又增加window与主缓存结构。

因此必须回答“它控制哪一层的准入”：

- 如果控制CPU primary admission，会改变缓存人口；
- 如果控制SSD backing，会与现有`SAVERAdmissionPolicy`重叠；
- 如果只拿它当victim ranker，就已经不是标准W-TinyLFU。

建议把它列为独立的“准入+替换”实验，不和LRU/SIEVE/LHD的纯驱逐对比混算。

论文：

- [TinyLFU: A Highly Efficient Cache Admission Policy](https://arxiv.org/abs/1512.00727)

### 3.3 LHD/成本密度

方向正确，但不能简单把recompute/load/store全部相加。

LHD原目标是基于条件概率估计单位“空间×驻留时间”的预期命中价值。

DDL-SAVER应共享成本测量，但针对动作分别决策：

- CPU驱逐：比较未来复用概率、连续前缀收益、字节和预计驻留时间；
- SSD准入：复用收益减去未来store成本；
- SSD promotion：比较load成本、recompute成本和请求deadline。

已经发生的store成本是沉没成本，不能因为“以前写得贵”就提高victim的保留价值。

推荐目标：

```text
value_density =
P(在有效窗口内再次复用)
× 连续完整前缀可避免的 recompute_us
÷ (bytes × expected_residence)
```

load/store成本在对应动作中单独扣除。

论文：

- [LHD: Improving Cache Hit Rate by Maximizing Hit Density](https://www.usenix.org/conference/nsdi18/presentation/beckmann)

### 3.4 Expert mixer

理论方向有价值，但当前还太早。

LeCaR原版只混合LRU/LFU两个专家，并依据regret概率随机选择；“生产确定性argmax”不是
原版LeCaR，需要另行命名和验证。

CACHEUS支持“互补专家优于单一复杂策略”的论点，但不能直接证明三到四个专家一定更好。

只有满足以下条件才值得做mixer：

- 不同专家在同一trace的不同区段确实分别获胜；
- victim决策低相关；
- regret相对oracle具有互补性；
- 维护多个shadow状态的CPU/内存成本没有吞掉收益。

第一版最多组合两个专家。

论文：

- [Driving Cache Replacement with ML-based LeCaR](https://www.usenix.org/system/files/conference/hotstorage18/hotstorage18-paper-vietri.pdf)
- [Learning Cache Replacement with CACHEUS](https://www.usenix.org/conference/fast21/presentation/rodriguez)

## 4. 三个必须纠正的关键表述

### 4.1 不是“当前策略丢了7个key”

当前权威聚合证据是：

- online：104个SSD promotion + 7个CPU-primary；
- LRU：111个SSD promotion；
- 两者CPU→GPU总恢复都是111块、1776 tokens。

所以这7块是恢复来源构成发生变化，不是总恢复直接少了7块。旧工件还不足以权威证明
两边七个key的逐key一一对应。

正确问题是：

> 为什么online将一部分恢复从SSD promotion变成CPU-primary，同时TTFT/E2E反而更差？

Belady可以帮助分析victim选择，但不能把这七块直接称为cache miss或重算损失。

### 4.2 completion特征确实可疑，但因果未闭合

当前`complete`特征值是`3.0`，初始加权贡献最高可达：

- prefix：0.30
- body：0.45
- decode：0.15

相对其他大多处于0–1范围的特征，它确实可能过强。

但当前日志没有完整候选集合、各候选得分和反事实排序，不能证明它造成了那次分叉。因此
只能做一个干净消融：

> completion权重置零，其他逻辑完全不动。

不能直接作为生产修复提交。

### 4.3 KV prefix收益不是逐块简单相加

只有从开头连续、完整、全部KV groups可恢复的prefix才能避免对应prefill。中间一个孤立块
即使“命中”，也不一定产生等量计算收益。

因此Belady、LHD和`loss_us`都必须按以下约束计算：

- canonical logical content；
- 全部预期KV groups；
- 连续前缀边界。

否则会高估孤立victim的价值。

## 5. 修订后的推进方案

### 5.1 阶段0：建立可信的策略无关访问流

这是当前唯一合理的下一步。

新增离线schema，至少包含：

- trace SHA、request/scenario/state；
- insert/touch/finish顺序；
- canonical logical content key；
- prefix位置及完整KV group集合；
- capacity bytes；
- ref/protected/backing eligibility；
- resident set、完整候选窗口及确定性tie-break；
- observed fanout，不得使用未来fanout；
- measured recompute/load/store成本；
- next-use distance和reuse-before-eviction仅作为离线标签。

必须严格区分：

1. 策略无关的逻辑访问流：用于公平比较和Belady。
2. 策略相关的scheduler物理事件：用于诊断真实系统。

二者不能混在一起。

如果现有日志不足，应增加diagnostic-only的victim decision事件，但不改manager、SSD、
payload、refcount或生产默认值。

### 5.2 阶段1：离线确定性基线

顺序建议：

1. LRU
2. ARC
3. 当前SAVER
4. 精确SIEVE
5. Belady/受连续前缀约束的Belady上界
6. LHD-inspired value density

同时用官方[libCacheSim](https://github.com/cacheMon/libCacheSim-python)对LRU/SIEVE/Belady
的普通命中结果做双实现交叉检查；项目自己的replay负责KV group、连续前缀和多级成本。

每次victim输出：

- decision sequence；
- resident/candidate hash；
- selected key；
- 算法原因；
- next-use distance；
- oracle regret；
- 连续可恢复tokens；
- avoided recompute_us；
- load/store成本；
- 策略CPU ns/decision；
- scan steps和metadata bytes/key。

### 5.3 阶段2：两个最小消融

只做两个，不搜索大量阈值：

- A：当前SAVER，completion贡献置零，保留历史reuse/Ghost。
- B：LHD-inspired value density。

SIEVE作为独立确定性候选，而不是与A/B混合。

W-TinyLFU另开“准入+替换”组，避免改变缓存人口后仍与纯驱逐结果直接比较。

### 5.4 阶段3：决定是否需要mixer

只有当离线结果显示：

- SIEVE、成本密度和当前SAVER分别在不同区段稳定获胜；
- 专家错误低相关；
- 两专家组合明显缩小oracle regret；

才实现两个专家的shadow regret。否则mixer只增加热路径成本，没有价值。

### 5.5 阶段4：一次原生固定A/B

只有以下门禁全部闭合后才允许：

- LRU与当前SAVER在策略无关replay中逐次candidate、victim、resident和命中结果100%重现；
- same-boundary correctness oracle可用；
- request/state/key/source attribution完整；
- 离线候选同时改善连续eligible reuse tokens和净saved-compute；
- 策略CPU成本明显小于预期计算收益；
- 不使用未来next-use/category/fanout数据。

原生只做一次固定trace/arrival/resource A/B，不运行正式goodput、容量搜索、完整消融或
最终矩阵。

## 6. 最终建议

建议正式采纳以下修订版路线：

> 先构建策略无关、连续前缀感知的离线回放；用LRU、ARC、当前SAVER、精确SIEVE和Belady
> 建立可信基线；随后只做completion=0与LHD-inspired value density两个消融。
> W-TinyLFU单独作为准入实验。只有证明专家互补后才做双专家mixer。

职责继续分开：

- ljx：SIEVE、value-density、后续expert的纯策略实现；
- gzy/数据层：访问流、decision telemetry、成本与物理source对账、原生A/B runner；
- 禁止策略代码进入manager/SSD/payload/refcount生命周期。

## 7. 证据边界

- 本报告是只读代码、文档、原始工件和论文审计，没有形成新性能证据。
- 没有运行云端、原生性能实验、正式goodput、容量搜索、完整消融或最终矩阵。
- 现有正式性能结论继续为No-Go。
- 下一步只有先闭合策略无关访问流和回放保真度，才能开始离线算法比较。
