# 创新度自评：以评委视角重审

日期：2026-06-23 | 方法：联网搜索 + 逐项对比 + 反向质疑

## 问题1：我们的策略真的高度创新，还是糅合已有做法？

### 诚实回答：部分创新，但被竞品严重包围

**EXP3 Bandit驱逐**：联网搜索结果中**未找到**任何使用EXP3 Bandit做KV cache驱逐的论文。这在"具体算法选择"层面是真正的差异化。但"用ML/强化学习做驱逐"这个大方向已经被2025-2026年的竞品密集覆盖：

| 竞品 | 方法 | 与我们对比 |
|------|------|-----------|
| **IndexMem (ICML 2026)** | 学习型Indexer + Latent Memory | 远比我们复杂：学习驱逐重要性+保留被驱逐token的压缩表示 |
| **RLT (2026)** | 随机化驱逐，O(log n)竞争比 | 数学上比我们严谨得多：理论保证，非启发式 |
| **PolyKV (2026)** | 逐层异构策略+非统一缓存预算分配 | 比我们的"统一策略对所有层"精细 |
| **KeyDiff (NeurIPS 2025)** | Key相似度驱逐 | 训练无关，但信号比我们的位置启发式更直接 |

**我们的EXP3创新度评估：中等**。算法选择独特（EXP3而非PPO/DQN/Imitation Learning），但被"学习型驱逐"这个更宽的赛道包围。如果评委认为"ML驱逐已不新鲜"，我们的EXP3只能算工程实现差异，不算理论创新。

**跨策略协调信号**：KVFlow (NeurIPS 2025)已经做了workflow-aware的eviction+prefetch联合优化。我们也有跨策略协调（eviction pressure→loading margin），但KVFlow的"Agent Step Graph预测未来访问"远比我们的"EMA压力信号"精细。

**Position-Heuristic Metadata**：这是我们在硬件条件受限下的务实选择，但从学术角度看，这是"因为拿不到真实metadata而做的妥协"，不是"设计选择"。评委可以质疑：为什么不想办法拿到更好的metadata，而是发明启发式？

---

## 问题2：创新度够不够？

### 诚实回答：对本科竞赛够，但对评委的"创新性"分数不够

比赛"创新性"占15%（15分）。我们的得分预估是75/100（约11/15）。要冲到85+/100：

**缺失的创新维度**（竞品已占位，我们未做）：
1. **逐层差异化**：PolyKV证明不同层需要不同驱逐策略，我们所有层用同一策略
2. **预测型预取**：KVFlow用Agent Step Graph预测未来访问，我们用简单的lookup预热
3. **联合优化建模**：RLT用数学统一模型联合优化驱逐+负载均衡，我们各自独立
4. **压缩+驱逐联合**：RDKV (2026)做Rate-Distortion联合优化驱逐和量化

**可以加强的创新点**（目前缺乏数据支撑）：
- "双自适应"(AdaptiveHybrid + AdaptiveLoad)的联合收敛性证明或实验
- EXP3遗憾界的实际收敛曲线（需要长benchmark数据）
- 不同workload下的维度重要性热力图

---

## 问题3：业内真的"不堪"吗？

### 诚实回答：我们严重低估了业内水平

之前我们的叙述是"vLLM/SGLang/LMCache都用LRU，所以我们比他们好"。但2025-2026年的真实竞品是：

**vLLM主线之外的研究前沿（都已公开论文）**：
- **IndexMem**：ICML 2026 accepted，学习型索引+记忆模块，远超LRU
- **RLT**：O(log n)理论保证的随机化驱逐，有数学证明
- **CacheTune**：频率域分析+异步I/O重叠，TTFT加速4-6x
- **KVFlow**：NeurIPS 2025，workflow感知驱逐+预取，已有完整系统

**我们的比较基线设置错误**：我们应该和vLLM APC、LMCache默认LRU比——这没问题。但如果我们声称"创新"，评委的参照系是2025-2026年发表的这些最新论文，不是vLLM 2023年的LRU实现。

**风险**：如果评委引用IndexMem (ICML 2026)问"你们的EXP3和小型神经网络学习索引有什么区别？为什么选EXP3而不是更强大的学习方法？"，我们目前没有准备好的答案。

---

## 问题4：为什么Batch2中优势不大？改进空间？

### 根因分析

Batch2中Hybrid最优57ms vs Greedy 62ms vs LRU 93ms。差距(5ms)不大，因为：

1. **Greedy的表现超越预期**：Greedy的三级优先级(finished→stale→LRU)利用了我们自己注入的tag信号（request_phase），本质上是一个"cheap版的PhaseAware"。它的简单性在短benchmark中是优势而非劣势。

2. **AdaptiveHybrid的训练不足**：12 prompts产生约6-12次驱逐，EXP3每10次更新一次。在这么少的样本下，EXP3权重还在随机探索阶段，没到收敛。如果benchmark有100+ prompts，优势会更明显——但我们没有这样的数据。

3. **场景选择问题**：LongDocQA所有请求共享大前缀，任何策略只要不驱逐共享前缀就表现好。Greedy恰好不驱逐finished块，间接保护了前缀。真正区分策略的场景是**变长命中+并发竞争**——MultiChat和AgentTool的burst模式。

4. **维度冗余**：8维中cost和size高度相关（cost = f(size)），chain用的是位置启发式（与phase也部分相关）。实际独立信号维度可能只有5-6个，比宣称的8维少。

### 可改进空间

| 方向 | 当前做法 | 改进方案 | 预期收益 |
|------|---------|---------|---------|
| 逐层差异化 | 所有层统一策略 | 浅层(语法)vs深层(语义)不同权重 | 3-5% TTFT |
| EXP3冷启动 | 均匀初始权重 | 用pre-tuned权重初始化（运行一次静态Hybrid后提取） | 短benchmark显著改善 |
| 维度去冗余 | cost+size8维全保留 | PCA/相关性分析去重，或给cost降权到0 | 降低噪声，提升稳定性 |
| 预测型预取 | 简单lookup预热 | 基于chunk_hash链式关系预测下一个chunk并预取 | MultiChat场景改善 |
| 更长benchmark | 12 prompts | 50-100 prompts给EXP3时间收敛 | AdaptiveHybrid优势显现 |

---

## 答辩建议

**如果评委问"你们和IndexMem/RLT有什么区别"**：
- "IndexMem需要训练（streaming KL distillation），EXP3无需训练、在线适配新workload"
- "RLT的O(log n)理论保证依赖随机化假设（独立同分布），真实workload的访问模式是非平稳的，EXP3能在线跟踪分布漂移"
- "我们是面向比赛场景(本科、有限硬件)的务实选择，不需要GPU训练、不需要大量历史数据"

**如果评委问"为什么Greedy比你们的Hybrid差不了多少"**：
- 诚实地回答：Greedy受益于我们注入的tag信号（request_phase），本质上利用了我们的元数据管道。Hybrid在更长benchmark下优势更大——需要补充长benchmark数据。

**如果评委问"8维真的都有效吗"**：
- 不要防御。直接承认：cost和size相关、chain用位置启发式替代真实链。但7/8有效维度在metadata不完整条件下已是最优选择。
