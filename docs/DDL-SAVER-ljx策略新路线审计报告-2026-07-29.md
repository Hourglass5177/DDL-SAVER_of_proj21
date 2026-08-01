# DDL-SAVER：ljx 策略新路线审计报告

日期：2026-07-29  
审计范围：DDL-SAVER 当前 `gzy` 代码、策略合同、480×4096 online/LRU 原始证据，以及 SIEVE、TinyLFU、LHD、LeCaR、CACHEUS、LRB 等相关论文与实现思路。

## 审计结论

这份方案大方向正确，结论为：

> 有条件采纳，方向评级 A-，实验与生产仍为 No-Go。

最值得立即推进的是：

> 先建立可信的策略离线回放与 Belady 上界，再比较 LRU、ARC、当前 SAVER、精确 SIEVE 和成本密度；不要现在就改生产默认值，也不要直接上 expert mixer。

方案约 70% 可以原样保留，30% 需要纠正，否则容易得到漂亮但无效的离线结果。

## 一、当前代码的真实情况

当前实际上有两套不同的在线学习逻辑。

### 1. CPU victim 驱逐

```text
SAVERAdvisoryCachePolicy
        ↓
SAVEREvictionEngine
```

使用八维特征、Ghost feedback 和乘法权重更新。真正的调用入口位于：

- `src/integration/vllm/offloading/policy.py`
- `src/saver/engine/eviction.py`

### 2. store/load/backing 决策

```text
SAVERPolicyEngine
        ↓
SAVERAdmissionPolicy
```

使用 reuse logistic、成本和 action outcome，代码位于：

- `src/saver/runtime/policy_engine.py`
- `src/saver/runtime/admission.py`

这两者不能混为一谈。替换八维驱逐评分，只会改变 CPU victim 顺序，不会自动解决 SSD backing、promotion、load utility 或 GPU 恢复问题。

另外：

- 当前活跃实现只有 `saver/lru/arc`。
- 主线没有 SIEVE、W-TinyLFU、LHD、Belady 或可用的离线策略模拟器。
- `experiments/replay_adaptive_trace.py` 是 HTTP 请求重放器，不是缓存策略模拟器。
- archive 中的旧 SIEVE 已退休，而且其中一个实现会在命中时 `move_to_end`，不符合 SIEVE 原论文“命中只置 visited bit、不移动对象”的语义，不能恢复复用。
- ARC 已是现有基线，ljx 的列表遗漏了它；但 ARC 走不同生产路径且不支持 deferred SSD，原生比较需要单独标注。

## 二、对 ljx 各项建议的逐项评价

| 建议                | 审计判断    | 修订意见                             |
| ----------------- | ------- | -------------------------------- |
| LRU 基线            | 完全采纳    | 必须首先做到与真实 LRU 逐决策重现              |
| SIEVE             | 强烈采纳    | 当前最适合的低复杂度新基线                    |
| W-TinyLFU         | 有条件采纳   | 它包含 admission，不能和纯 victim 排序混为一组 |
| 简化 LHD            | 采纳思路    | 应命名为 LHD-inspired value density  |
| 当前 SAVER          | 必须保留    | 才能判断现有在线学习究竟损失在哪里                |
| ARC               | 应补入     | 离线基线可用，原生路径需区别对待                 |
| Belady            | 强烈采纳    | 只能作为离线上界，且要定义 KV prefix 约束       |
| expert mixer      | 暂缓      | 先证明专家之间真的互补                      |
| LRB               | 正确地放到最后 | 当前没有足够可靠的 next-use 训练标签          |
| 删除 completion 强驱逐 | 只做隔离消融  | 目前没有证据证明它导致了线上分叉                 |

### SIEVE

这是第一候选，判断合理。

原算法只需要一个 FIFO 队列、一个 hand 和每对象一个 visited bit；命中只置位，驱逐时跳过并清除 visited 对象，不重排队列。论文在大量 Web cache trace 上证明了低 miss ratio 和低锁开销，但这些结果不能直接外推为 KV cache 性能收益，必须在我们的 480×4096 trace 上验证。

论文：

- [SIEVE is Simpler than LRU](https://www.usenix.org/conference/nsdi24/presentation/zhang-yazhuo)

### W-TinyLFU

TinyLFU 原本就是 admission policy：它比较新对象与 victim 的近期频率，决定新对象是否值得进入缓存；W-TinyLFU 又增加 window 与主缓存结构。

因此必须回答“它控制哪一层的准入”：

- 如果控制 CPU primary admission，会改变缓存人口；
- 如果控制 SSD backing，会与现有 `SAVERAdmissionPolicy` 重叠；
- 如果只拿它当 victim ranker，就已经不是标准 W-TinyLFU。

建议把它列为独立的“准入+替换”实验，不和 LRU/SIEVE/LHD 的纯驱逐对比混算。

论文：

- [TinyLFU: A Highly Efficient Cache Admission Policy](https://arxiv.org/abs/1512.00727)

### LHD/成本密度

方向正确，但不能简单把 recompute/load/store 全部相加。

LHD 原目标是基于条件概率估计单位“空间×驻留时间”的预期命中价值。

DDL-SAVER 应共享成本测量，但针对动作分别决策：

- CPU 驱逐：比较未来复用概率、连续前缀收益、字节和预计驻留时间；
- SSD 准入：复用收益减去未来 store 成本；
- SSD promotion：比较 load 成本、recompute 成本和请求 deadline。

已经发生的 store 成本是沉没成本，不能因为“以前写得贵”就提高 victim 的保留价值。

推荐目标：

```text
value_density =
P(在有效窗口内再次复用)
× 连续完整前缀可避免的 recompute_us
÷ (bytes × expected_residence)
```

load/store 成本在对应动作中单独扣除。

论文：

- [LHD: Improving Cache Hit Rate by Maximizing Hit Density](https://www.usenix.org/conference/nsdi18/presentation/beckmann)

### Expert mixer

理论方向有价值，但当前还太早。

LeCaR 原版只混合 LRU/LFU 两个专家，并依据 regret 概率随机选择；“生产确定性 argmax”不是原版 LeCaR，需要另行命名和验证。

CACHEUS 支持“互补专家优于单一复杂策略”的论点，但不能直接证明三到四个专家一定更好。

只有满足以下条件才值得做 mixer：

- 不同专家在同一 trace 的不同区段确实分别获胜；
- victim 决策低相关；
- regret 相对 oracle 具有互补性；
- 维护多个 shadow 状态的 CPU/内存成本没有吞掉收益。

第一版最多组合两个专家。

论文：

- [Driving Cache Replacement with ML-based LeCaR](https://www.usenix.org/system/files/conference/hotstorage18/hotstorage18-paper-vietri.pdf)
- [Learning Cache Replacement with CACHEUS](https://www.usenix.org/conference/fast21/presentation/rodriguez)

## 三、三个必须纠正的关键表述

### 1. 不是“当前策略丢了 7 个 key”

当前权威聚合证据是：

- online：104 个 SSD promotion + 7 个 CPU-primary；
- LRU：111 个 SSD promotion；
- 两者 CPU→GPU 总恢复都是 111 块、1776 tokens。

所以这 7 块是恢复来源构成发生变化，不是总恢复直接少了 7 块。旧工件还不足以权威证明两边七个 key 的逐 key 一一对应。

正确问题是：

> 为什么 online 将一部分恢复从 SSD promotion 变成 CPU-primary，同时 TTFT/E2E 反而更差？

Belady 可以帮助分析 victim 选择，但不能把这七块直接称为 cache miss 或重算损失。

### 2. completion 特征确实可疑，但因果未闭合

当前 `complete` 特征值是 `3.0`，初始加权贡献最高可达：

- prefix：0.30
- body：0.45
- decode：0.15

相对其他大多处于 0–1 范围的特征，它确实可能过强。

但当前日志没有完整候选集合、各候选得分和反事实排序，不能证明它造成了那次分叉。因此只能做一个干净消融：

> completion 权重置零，其他逻辑完全不动。

不能直接作为生产修复提交。

### 3. KV prefix 收益不是逐块简单相加

只有从开头连续、完整、全部 KV groups 可恢复的 prefix 才能避免对应 prefill。中间一个孤立块即使“命中”，也不一定产生等量计算收益。

因此 Belady、LHD 和 `loss_us` 都必须按以下约束计算：

- canonical logical content；
- 全部预期 KV groups；
- 连续前缀边界。

否则会高估孤立 victim 的价值。

## 四、修订后的推进方案

### 阶段 0：建立可信的策略无关访问流

这是当前唯一合理的下一步。

新增离线 schema，至少包含：

- trace SHA、request/scenario/state；
- insert/touch/finish 顺序；
- canonical logical content key；
- prefix 位置及完整 KV group 集合；
- capacity bytes；
- ref/protected/backing eligibility；
- resident set、完整候选窗口及确定性 tie-break；
- observed fanout，不得使用未来 fanout；
- measured recompute/load/store 成本；
- next-use distance 和 reuse-before-eviction 仅作为离线标签。

必须严格区分：

1. 策略无关的逻辑访问流：用于公平比较和 Belady。
2. 策略相关的 scheduler 物理事件：用于诊断真实系统。

二者不能混在一起。

如果现有日志不足，应增加 diagnostic-only 的 victim decision 事件，但不改 manager、SSD、payload、refcount 或生产默认值。

### 阶段 1：离线确定性基线

顺序建议：

1. LRU
2. ARC
3. 当前 SAVER
4. 精确 SIEVE
5. Belady/受连续前缀约束的 Belady 上界
6. LHD-inspired value density

同时用官方 [libCacheSim](https://github.com/cacheMon/libCacheSim-python) 对 LRU/SIEVE/Belady 的普通命中结果做双实现交叉检查；项目自己的 replay 负责 KV group、连续前缀和多级成本。

每次 victim 输出：

- decision sequence；
- resident/candidate hash；
- selected key；
- 算法原因；
- next-use distance；
- oracle regret；
- 连续可恢复 tokens；
- avoided recompute_us；
- load/store 成本；
- 策略 CPU ns/decision；
- scan steps 和 metadata bytes/key。

### 阶段 2：两个最小消融

只做两个，不搜索大量阈值：

- A：当前 SAVER，completion 贡献置零，保留历史 reuse/Ghost。
- B：LHD-inspired value density。

SIEVE 作为独立确定性候选，而不是与 A/B 混合。

W-TinyLFU 另开“准入+替换”组，避免改变缓存人口后仍与纯驱逐结果直接比较。

### 阶段 3：决定是否需要 mixer

只有当离线结果显示：

- SIEVE、成本密度和当前 SAVER 分别在不同区段稳定获胜；
- 专家错误低相关；
- 两专家组合明显缩小 oracle regret；

才实现两个专家的 shadow regret。否则 mixer 只增加热路径成本，没有价值。

### 阶段 4：一次原生固定 A/B

只有以下门禁全部闭合后才允许：

- LRU 与当前 SAVER 在策略无关 replay 中逐次 candidate、victim、resident 和命中结果 100% 重现；
- same-boundary correctness oracle 可用；
- request/state/key/source attribution 完整；
- 离线候选同时改善连续 eligible reuse tokens 和净 saved-compute；
- 策略 CPU 成本明显小于预期计算收益；
- 不使用未来 next-use/category/fanout 数据。

原生只做一次固定 trace/arrival/resource A/B，不运行正式 goodput、容量搜索、完整消融或最终矩阵。

## 五、最终建议

建议正式采纳以下修订版路线：

> 先构建策略无关、连续前缀感知的离线回放；用 LRU、ARC、当前 SAVER、精确 SIEVE和 Belady 建立可信基线；随后只做 completion=0 与 LHD-inspired value density 两个消融。W-TinyLFU 单独作为准入实验。只有证明专家互补后才做双专家 mixer。

职责继续分开：

- ljx：SIEVE、value-density、后续 expert 的纯策略实现；
- gzy/数据层：访问流、decision telemetry、成本与物理 source 对账、原生 A/B runner；
- 禁止策略代码进入 manager/SSD/payload/refcount 生命周期。

## 六、本次审计状态

- 审计时本地 `gzy` 与本地 `develop` 均位于 `358f48a7a8491d576b3b39ddbd6b4721243edb7f`。
- 当时 `gzy` 比 `origin/gzy` 超前 3 个提交，尚未同步远端。
- 本次工作仅为只读审计，没有修改项目文件，没有运行云端或性能实验。
- 
