# Ghost-PACE策略改革实现与合同审计

日期：2026-08-04
实现起点：`gzy@d2c89d79b3586bfb496be5e4bf27c8a1ba2e4f4b`
Fast checkpoint：`gzy@abf2d7c57fc92e535613905203f8ef2f59fa5f11`
PACE v2源码checkpoint：`gzy@053cfd1f70a48295546a4e21639045018708f230`
证据级别：本地实现、聚焦正确性、当前commit成本画像和一次canonical calibration Fast；没有
运行Candidate repeat、heldout、原生策略A/B、goodput或容量搜索

## 1. 结论

本轮没有复活ARC-LRU v2，也没有把LRU换名包装。新增非默认候选`pace`（CLI/输入别名
`ghost-pace`）在高压力且尚无反馈时以prefix-survival和reuse-density为主要先验，recency
只保留为安全专家；后续真实Ghost loss仍可改变三者权重。它继承初赛在线学习的核心特点：

- 只用已经发生的access、hit/miss、成功eviction和后续Ghost recall在线更新；
- 低/高压力各有fast/slow记忆，既能快速跟随phase shift，也保留较慢的稳定记忆；
- 没有Ghost recall时不虚构奖励，过旧反馈只记为censored；
- 低压力先验偏recency，高压力先验为recency/reuse-density/prefix-survival
  `0.12/0.24/0.64`，不是“主要还是LRU”；
- 仍只读`max(64,4*n)`的LRU顺序物理候选窗口，选择与临时空间为`O(window)`。

Fast已经给出No-Go。Ghost-PACE v1相对LRU的普通命中提高`0.673014 pp`，但主指标连续prefix
只提高`0.251465 pp / 4,944 tokens`，仅擦过`+0.25 pp`门；total-wall P95约为LRU的
`2.041x`，低于3x guardrail；逻辑净节省却低LRU `48.378986 s`，硬门失败。source-first三方
重现语义稳定且fallback为0，因此失败不能归因于随机漂移、身份错配或比较器旧缺陷。v1不得
进入heldout或原生A/B。

这仍不能声明原生上下文、吞吐或物理命中提升。原生有效上下文倍数、confirmed goodput和物理
连续prefix命中保持`N/A`。`decision_cpu_ns`继续只表示selection wall elapsed；成本代理使用
更完整的total wall，但仍不是原生性能。

## 2. 当前调用链与状态所有权

```text
vLLM scheduler / primary CachePolicy
        |
        |  ref==0、非protected、LRU顺序物理key窗口
        v
SAVERAdvisoryCachePolicy.evict
        |
        v
SAVERPolicyCoordinator.rank_eviction_candidates
        |
        +-- mode=lru  -> 窗口前n个物理key
        +-- mode=saver-> SAVEREvictionEngine（历史八维Ghost-MW）
        +-- mode=pace -> PACEEvictionEngine（新三专家PACE）
        +-- mode=arc  -> vLLM ARCCachePolicy独立路径
```

状态所有权：

| 状态 | 所有者 | 是否参与当前victim |
|---|---|---|
| resident顺序、ref、protected、实际删除 | vLLM `CachePolicy`/primary manager | 是；adapter只筛安全窗口 |
| token位置、access/reuse、依赖、CPU/SSD resident、压力 | scheduler单owner的`SAVERPolicyCoordinator` | 是；缺失保持`None` |
| 三专家fast/slow权重 | `PACEEvictionEngine`内的`PressureAdaptiveExpertWeights` | 是；常数规模 |
| pending victim proposal | `PACEEvictionEngine` | 是；下一decision前未提交即丢弃 |
| 512项Ghost registry | `PACEGhostTracker` | 不直接改当前分数；只驱动以后权重 |
| store/load/backing reuse与action outcome | `SAVERPolicyEngine`/`SAVERAdmissionPolicy` | 不直接排序victim |
| payload、allocator slot、ref count、SSD文件、promotion flight | vLLM/数据面 | 策略不可读写 |

反馈事务固定为：`select proposal -> cache实际删除 -> record_eviction -> 后续真实access ->
Ghost recall -> 乘法权重更新`。fallback、未删除proposal、resource skip和“长时间没回来”都不
产生正学习。

## 3. 历史尝试与继承边界

| 方案 | 已有证据 | 失败/暂缓原因 | 可继承经验 | 禁止复活部分 |
|---|---|---|---|---|
| LRU | bounded calibration连续prefix `59.4434%`，selection `0.5256s`，逻辑净节省`71.7281s` | 只看最近，资源受限和working-set shift时缺少价值判断 | 安全候选顺序、tie-break、baseline | 不把LRU微调冒充在线学习创新 |
| 历史`saver` | 初赛Ghost闭环和跨场景适应性；准确名称为“Ghost引导的负熵正则乘法权重更新” | learner看不到有效压力；八维Python热路径重；victim与store/load/backing分裂 | 真实Ghost regret、scheduler时钟、事务反馈 | 不称完整FTRL-Proximal；不恢复随机无界探索 |
| 精确SIEVE | Stage 1已有合规full/window-local实现 | 初轮仅751 hits；Web cache优势不能直接外推连续KV prefix | 极低元数据、scan/churn基线 | archive中命中`move_to_end`的伪SIEVE禁止恢复 |
| TinyLFU/W-TinyLFU | 论文证明频率准入对skew有效 | 它是admission，不是纯victim；会改变缓存人口和SSD准入 | 后续单独“准入+替换”冲刺 | 不截取frequency sketch后仍称标准W-TinyLFU |
| LHD/value density | Stage 1有v2/v3，prefix-density修复orphan和连续span | 成本/驻留时间代理不稳；Python score昂贵；旧结果曾不可解释 | 单位字节的prefix价值、动作成本分账 | 不把已发生store成本当保留价值；不把孤立hit等价连续收益 |
| 旧ARC bounded/full | v2修复后semantic稳定；bounded连续`59.4759%`，只比LRU高`0.0326pp` | selection `5.3581s`，净节省低LRU `6.682%`；full更差 | 当前窗口和反馈事务必须闭合 | 禁止窗口外T1/T2对象影响bounded victim、full resident扫描和追加seed/rate |
| Belady | bounded ordinary `60.6071%`，continuous观测`60.5493%` | 使用未来，只是oracle；continuous不是其硬上界 | 普通命中保守上界、regret定位 | 任何next-use/future fanout进入在线输入 |
| LeCaR/CACHEUS式专家混合 | 文献支持小缓存/变化负载下在线专家互补 | 完整expert shadow和随机选择过重；项目尚无原生互补证据 | Ghost延迟loss、少量互补专家、fast adaptation | 不照搬全resident LFU/ARC/LIRS shadow，不宣称论文regret保证 |

Stage 0/1、ARC-LRU v2和四策略校准均冻结，不重做。

## 4. 按影响排序的瓶颈

### P0：最终指标证据缺口

当前最高目标应依次是原生有效上下文扩展倍数、confirmed goodput/吞吐、物理连续prefix命中，
最后才是平均访问延迟。现有canonical replay只能筛选replacement质量，不能模拟active refs、
GPU调度、队列、physical load completion或饱和吞吐。因此任何“上下文/吞吐已提升”表述目前
都是错误的。

### P1：信号质量

旧learner只有recency/reuse等间接特征，`cpu_pressure`没有进入真实victim engine。单纯
occupancy又会在replacement发生时几乎总为1，无法区分低/高访问压力。当前修复使用已发生
CPU hit/miss的EWMA（`alpha=0.05`）作为`0.85`主信号，occupancy只作`0.15`下限；逻辑和生产
共用公式。它能表达working-set churn，但逻辑high-burst仍不含并发、active ref或队列，不能
作为原生压力证据。

### P2：算法质量

连续prefix价值不是散点block hit。生产prefix-survival专家使用首次观测位置及可用的dependent、
shared degree和完整性保护更靠前、能解锁更长后缀的块；逻辑回放只能同义观测首次位置，另外
三项保持未观测，不能伪造。Fast证实这一缺口实际影响主指标：普通命中多`13,232` tokens，
连续prefix只多`4,944`，说明保住了不少孤立后段块，却没有同比保护首断点以前的完整链。

分段适应也不足：`cold_start/learn`贡献全部连续增益的`62.46%`，`shift/adapt/recall`合计只占
`37.54%`；`multi_tenant`单场景贡献`72.82%`，RAG退化`624` tokens。Ghost recall和压力bank
存在，但当前证据不支持“压力越高、迁移越强时优势越来越大”的目标表述。

### P3：Python热路径

新路径没有full-resident扫描，复杂度也严格为`O(window)`，但常数完全不合格。每次decision为
64个候选创建dataclass，运行多轮`log1p`、min/max归一化，构造expert/combined/blame多层dict，
再用反复分配列表的median-of-medians选通常只需的1个victim。实测select P95从LRU
`15.146 us`升到`1,195.696 us / 78.94x`；select总增量`44.644285 s`占total-wall增量
`91.70%`。

total-wall P95为`2.041x`，按用户允许的1–3x速度退化本身不应否决显著主指标收益；真正失败是
收益太小，无法支付增量成本。当前新增连续prefix只产生`0.304719 s`毛收益，要求额外wall减少
`99.37%`才净正；即使命中达到bounded Belady连续天花板，也至少要减少`97.25%`。因此下一版
必须把学习移出selection热路径，而不是继续微调浮点权重。

### P4：跨tier协调

victim和store/load/backing仍由两个learner拥有。当前Ghost recall会继续进入轻量action
feedback，避免完全割裂，但首个Fast保持相同准入/backing合同，不能同时改缓存人口后再把收益
归因给replacement。TinyLFU或新的pressure admission必须另开冲刺。

## 5. 哪些信号可能预测未来连续prefix复用

以下先保留根据冻结[v3场景机制](../../src/runtime/adaptive_trace.py)和当前可观测输入做的机制审计，
再用Fast结果校验。`phase/scenario/reuse_intent/tenant`只用于事后切片，策略本身不可读。

| 阶段 | 此时真正可用的预测信号 | PACE应有行为 | 主要风险 |
|---|---|---|---|
| cold_start | prefix位置、完整性、当前LRU顺序；几乎没有可信reuse/Ghost历史 | 用prefix-survival保护能解锁长后缀的早期块，并保留recency保险 | 高压先验可能在未学习时选错；不能把场景标签当冷启动提示 |
| learn | 已发生exact repeat、access/reuse count、首批成功ready后的Ghost recall；生产另有请求完成后的dependent | fast bank开始惩罚造成短期recall的专家，reuse-density权重可增长 | feedback稀疏且延迟，逻辑回放不能伪造生产dependent |
| shift | miss EWMA上升、新工作集recency；生产请求完成后可得到新父链；旧frequency/slow记忆开始过时 | 高压bank和fast memory快速转向新prefix，slow bank只作稳定器 | occupancy几乎总满，单独使用它没有辨识力；旧热度会拖慢转向 |
| adapt | 新工作集重复、dependent、Ghost regret都已积累 | fast/slow合成：前者跟随，后者降低抖动 | 如果Ghost registry溢出或recall太晚，更新被censor |
| recall | 旧key真实再访问、旧reuse历史、Ghost年龄与blame | Ghost loss直接惩罚当初支持错误eviction的专家，slow memory帮助恢复A类模式 | 未recall不能当正确eviction；超时只能记未知，不能奖励 |

实际连续prefix分段如下；`headroom captured`以同phase bounded Belady连续prefix减LRU为分母：

| phase | Ghost vs LRU tokens | 增益pp | Belady headroom captured |
|---|---:|---:|---:|
| cold_start | +1,536 | +0.390625 | 57.83% |
| learn | +1,552 | +0.394694 | 25.66% |
| shift | +624 | +0.158691 | 12.38% |
| adapt | +512 | +0.130208 | 12.70% |
| recall | +720 | +0.183105 | 18.15% |

所有phase都为正是可继承信号，但后半程适应没有扩大优势；强结果集中在冷启动和早期学习，不能
据此宣称高压shift/adapt/recall越跑越好。

六类场景的可预测结构并不相同：

| 场景 | 合法且可能有用的在线信号 | 不可直接使用/当前缺口 |
|---|---|---|
| RAG热文档迁移 | 早期token位置、重复块；生产另有完成请求的dependent链和shared degree | 文档/检索类别标签不可读；逻辑Fast不能评估后两项，相似查询也不保证逻辑block相同 |
| conversation | 早期prefix、连续turn父链、session内recency、旧turn Ghost recall | session ID不可读；逻辑回放无法看到同时active的共享请求 |
| agent分支/重试 | shared system前缀、branch前部位置、重试reuse、Ghost regret | Agent Step Graph和未来tool计划属于未来信息，KVFlow式预取不可照搬 |
| code scan | 目录局部性留下的recency/dependent、scan造成的高miss churn | 文件/目录标签不可读；顺序扫描可能制造伪dependent，需看分段退化 |
| multi-tenant干扰 | 每个内容自身的reuse/recency、压力上升、生产shared degree | tenant ID不可读，因此PACE不能声称公平性或tenant隔离收益 |
| cold-hot migration | miss EWMA识别A→B压力，fast bank跟B，slow/Ghost帮助B→A recall | 逻辑arrival不含真实并发/active ref/queue；这是最关键但仍非原生的适应性筛选场景 |

实际连续prefix场景切片为：

| 场景 | Ghost vs LRU tokens | 增益pp | Belady headroom captured |
|---|---:|---:|---:|
| agent | +928 | +0.283203 | 58.59% |
| code_scan | +592 | +0.180664 | 19.58% |
| cold_hot_migration | +368 | +0.112305 | 7.30% |
| conversation | +80 | +0.024414 | 3.97% |
| multi_tenant | +3,600 | +1.098633 | 59.52% |
| rag | -624 | -0.190430 | -15.48% |

`multi_tenant`贡献总增益的`72.82%`，migration/conversation几乎没有吃到可用headroom，RAG还
出现负收益。下一版必须把“连续链首断点”作为显式当前状态价值，不能继续用普通reuse改善替代
连续prefix改善。

结论是：直接预测未来的不是“场景名称”，而是过去已经显现的连续结构、复用密度、错误淘汰
recall和压力变化。token位置/dependent最贴近连续prefix价值；reuse/recency提供稳定热点和保险；
miss EWMA只判断何时应更激进地切换专家，本身不预测某个key会复用。

## 6. 前沿技术对比

| 技术 | 与DDL-SAVER适配点 | 复杂度/风险 | 结论 |
|---|---|---|---|
| [LeCaR](https://www.usenix.org/system/files/conference/hotstorage18/hotstorage18-paper-vietri.pdf) | Ghost regret和乘法权重最接近初赛特色；论文报告小cache相对working set时优势更大 | 原版LRU/LFU全局状态和随机专家选择不能直接放进64-window | 继承反馈思想，不照搬名称与实现 |
| [CACHEUS](https://www.usenix.org/conference/fast21/presentation/rodriguez) | 证明scan/churn/recency/frequency专家互补和全适应性有价值 | 多个ARC/LIRS/LFU shadow太重，缺少prefix目标 | 三个轻量评分专家，不维护多个完整cache |
| [Delayed-feedback MAB](https://arxiv.org/abs/2009.11330) | eviction错误只能在未来miss/recall时出现，与Ghost天然一致 | 论文把超时反馈设零成本；本项目不能把未recall当奖励 | 只采用延迟衰减，超时记censored |
| [SIEVE](https://www.usenix.org/conference/nsdi24/presentation/zhang-yazhuo) | 极低命中开销，适合吞吐guardrail和scan | Web object miss ratio不等于连续KV prefix；hand语义与固定LRU窗口冲突 | 保留独立基线，不作为PACE核心 |
| [TinyLFU](https://arxiv.org/abs/1512.00727) | 有界frequency sketch可抑制一次性污染 | 改变admission人口，和当前纯replacement A/B不公平 | Candidate后另开准入冲刺 |
| [LHD](https://www.usenix.org/system/files/conference/nsdi18/nsdi18-beckmann.pdf) | value/bytes/residence适合异构KV成本 | 可靠reuse horizon和动作成本尚不足；浮点热路径重 | 只继承reuse-density/prefix-density特征 |
| [Learning-augmented caching](https://proceedings.mlr.press/v139/chledowski21a/chledowski21a.pdf) | 提醒学习器必须有经典在线策略保险 | 项目没有合法next-use predictor，不能引入未来预测 | recency专家和LRU fallback充当保险 |
| [KVCache Cache in the Wild](https://www.usenix.org/conference/atc25/presentation/wang-jiahao) | 生产KV reuse具有类别差异且有限容量下策略更重要 | 类别标签若来自固定场景会泄漏；公开trace结论不能外推 | 在线从行为适应，不读取scenario类别 |
| [vLLM APC设计](https://docs.vllm.ai/en/v0.10.0/design/automatic_prefix_caching.html) | 官方本身按ref=0、LRU、同时间时优先最长prefix尾部；证明prefix结构是合法在线信号 | 不能修改vLLM数据面或ref生命周期 | 只在公开CachePolicy候选上加prefix价值 |
| [KVFlow](https://arxiv.org/abs/2507.07400) | steps-to-execution显示工作流未来距离能提高agent prefix复用 | 依赖已知Agent Step Graph和prefetch，违反本轮无未来/不改异步数据面 | 不直接采用；未来仅在真实scheduler公开计划时重审 |

推荐方向因此不是“SIEVE替代LRU”或“恢复大ARC”，而是当前Ghost-PACE：以LRU作低压保险，
在高miss churn下把决策权转向连续prefix和复用密度，用真实Ghost regret在线校正。

## 7. 本轮实现

核心代码：

- `src/saver/scoring/pace_learner.py`：三专家0–15 tier、17档压力bank、fast/slow负熵正则乘法
  更新、Ghost censor/overflow审计、反馈时compiled weights重建和严格snapshot恢复；
- `src/saver/engine/pace_eviction.py`：固定物理窗口内反馈编译单扫/分组选择、精确物理victim数、
  pending proposal、每逻辑块一次成功删除commit和delayed recall；
- `experiments/policy_replay/policies.py`：同义`ghost-pace.v2`离线adapter；`ghost-pace.v1`只保留
  历史No-Go工件身份；
- `src/integration/vllm/offloading/policy.py`、`spec.py`、`manager.py`：非默认`pace`接线，默认
  `saver`不变；ARC不再错误创建未使用的SAVER learner；
- `src/runtime/saver_bench.py`、`experiments/run_competition_metrics.py`：显式
  `--saver-policy-mode pace`及结果身份，不使用ablation伪装；
- `experiments/policy_replay/native_snapshot.py`：PACE learner snapshot可独立恢复，并携带
  logical content/KV-group geometry重现物理victim。

合同与门禁：

- 回放压力只由安全resident/capacity与已发生hit/miss派生，metadata中的phase/scenario/
  pressure_class改名不改变semantic SHA；
- 候选窗口明确记录physical/logical单位、KV group数和请求物理victim数；
- feedback明确`logical_applied`，不冒充物理completion；
- timing拆为context/select/apply/feedback/total，历史`decision_cpu_ns`保持selection wall；
- calibration硬门为连续prefix `+0.25pp`、逻辑净节省严格更高、eviction-decision
  total-wall P95不超过LRU 3x；
- evaluation只给logical eligibility，native资格固定false；
- `window_analysis`已修复新增timing导致semantic SHA漂移的问题。

## 8. 缺陷台账

| ID | 缺陷 | 状态 |
|---|---|---|
| D01 | replay未提供pressure，策略可能读取analysis label | 已修复；安全snapshot + relabel不变测试 |
| D02 | high-burst只改变arrival，顺序回放不含并发/active ref/queue | 保持公开限制；原生前不得称资源压力收益 |
| D03 | “固定64候选”混淆物理key和完整逻辑块 | 已修复；`max(64,4*n)`及1/2/4 group测试 |
| D04 | replay feedback曾全部立即success且scope不明 | 已修复logical outcome/scope；仍不冒充物理 |
| D05 | Ghost overflow、覆盖和过期原因不可见 | PACE已分别计数；历史`saver`仅保留兼容 |
| D06 | phase/scenario/pressure_class泄漏风险 | 已修复输入类型与relabel semantic测试 |
| D07 | `decision_cpu_ns`名字误导且遗漏context/feedback | 已拆五段total wall，保留历史兼容 |
| D08 | `+0.25pp`与3x停止线未写进比较器 | 已硬编码并校验 |
| D09 | 逻辑资格曾命名成native candidate | 已拆logical/native，native固定false |
| D10 | `net_prefix_saved_us`容易被误当原生性能 | 保留历史名但新增明确logical proxy scope |
| D11 | `window_analysis`把新timing算入semantic SHA | 已修复并用带timing工件覆盖 |
| D12 | PACE diagnostic snapshot不能独立reference replay | 已实现learner restore与同victim测试 |
| D13 | 本机默认Python缺`pytest` | 记录环境缺陷；使用既有`proj21-vllm`环境验证 |
| D14 | native revision/content hash authority仍未闭合 | 未修复；原生资格继续false |
| D15 | 正式bench CLI尚未暴露`pace`直选项 | 已修复；底层/competition runner显式selector与身份，物理诊断拒绝覆盖 |
| D16 | 首次Sol-high回执被截断，导致重复委派 | 平台工作流缺陷；已公开说明并关闭两个Agent |
| D17 | eviction `decision_total`未覆盖普通hit/无eviction access上的策略维护 | 已公开scope；逻辑3x只作decision guardrail，完整成本留给原生吞吐/profiling |
| D18 | 六场景标签若进入策略会形成标签泄漏，且multi-tenant无法仅靠内容信号证明公平 | 标签仍只供analysis；不作公平性claim |
| D19 | 逻辑回放没有生产active-request `shared_prefix_degree` | 已从伪0改为显式未观测并中性化；收益留给native snapshot/A/B |
| D20 | 多KV-group生产压力曾用首个物理group代表完整逻辑hit/miss | 已修复；任一缺组确认miss、全组resident才确认hit、不完整保持未知并计数 |
| D21 | replay在需求到达时提前消费Ghost，早于生产真实ready | 已修复；只在成功logical hit/insert反馈消费，失败insert不学习 |
| D22 | replay相邻access次数曾冒充生产request-finish后缀`dependent_count` | 已删除伪信号；logical replay显式未观测并中性化 |
| D23 | replay曾用最近access位置改写`token_start`，生产则保留首次观测位置 | 已对齐为首次观测稳定语义 |
| D24 | replay把“完整KV group”误写成生产owner完成语义`is_complete=True` | 已修复为未观测并中性化 |
| D25 | replay失败insert仍会污染access/reuse历史，或反向丢掉已发生CPU miss | 已修复；失败只保留lookup miss压力，不提交历史/Ghost/reuse |
| D26 | 原始压力全缺失时snapshot仍把中性插值写成`pressure_available=true` | 已拆分有效插值与原始可用性；记录`0.5/false` |
| D27 | PACE native replay曾直接信任最终pressure，未从raw分量重算 | 已修复；occupancy/EWMA/样本数/availability/公式必须闭合，伪改pressure拒绝 |
| D28 | 生产fallback或过期proposal可能被后续物理淘汰误提交为Ghost学习样本 | 已修复；每轮先丢弃未应用proposal，只有本轮有效proposal的实际删除可commit；无proposal fallback测试闭合 |
| D29 | `current-status`仍把旧`02831a5c`写成最新实验代码身份 | 已修复；明确当前基线`d2c89d79`及本轮未提交策略/回放/runner改动 |
| D30 | replay按完整逻辑块评分，生产PACE却曾把每个物理KV group独立评分，group交错时可能破坏多个逻辑块 | 已修复；不扩物理窗口，按native content合并可见group评分并精确返回`n`个物理victim；交错2-group测试闭合 |
| D31 | 同一多group逻辑淘汰曾登记多个物理Ghost并在一次逻辑回访中重复更新 | 已修复；Ghost key改为逻辑content，首次实际删除只commit一次，全部group ready后只recall一次 |
| D32 | 逻辑access stream没有生产物理KV-group的真实LRU交错/安全过滤顺序 | 保持公开证据限制；单group bounded可同义，多group只是完整逻辑块投影，须由native snapshot和完整group physical reconciliation闭合 |
| D33 | 汇总把物理eviction条数当学习活动，并把PACE权重更新写入`ftrl_updates` | 已修复分账；保留物理兼容计数，新增learner/logical commit及PACE更新计数，FTRL兼容字段排除PACE |
| D34 | 多group完整ready判断若逐回调扫描请求全部ready key，会把反馈热路径放大到请求长度 | 已修复；按request/content增量累计group集合，单次回调平均O(1)，生命周期边界清理 |
| D35 | `reuse-density`使用`max(access_count,reuse_count)`，正常关系下显式reuse永远被access支配，首访scan对象获得过度保护 | 已修复；v2 tier以确认reuse的bit-length双权重为主，`access_count-1`只作低权重健壮性项；首访与复用排序测试闭合 |
| D36 | 三专家snapshot只记录算法名，评分公式变化缺少独立身份 | 已修复；v2生产/replay/native共同绑定`pace.feedback-compiled-prefix-frontier-tier.v3`及compiled-state contract并拒绝不一致重放 |
| D37 | comparison把`heldout_trace`作为calibration硬门，导致Fast即使其余全通过也永远不合格 | 已修复；calibration不需要heldout authority，heldout仍须完整source/preregistration闭合 |
| D38 | calibration `compare` CLI强制伪造heldout专用参数，且只在heldout重新执行三策略decision semantics | 已修复；参数按角色条件必需，CLI对calibration/heldout都执行三方source reproduction |
| D39 | source reproducer把cost profile传给明确拒绝成本输入的`ghost-pace.v1`构造器 | 已修复；PACE按无成本策略重建，成本只用于三方evaluation代理 |
| D40 | 冻结cost profile绑定`02831a5c`，不能用于当前策略commit | 已修复；`abf2d7c`低压原生action cost刷新通过，104条raw samples与source SHA闭合，新profile SHA为`84ea511e...a83c` |
| D41 | 云端常驻仓库停在`5a1727a`、落后远端且有10个历史修改和两个`.orig`文件 | 已隔离；未reset/stash/覆盖，Fast在独立clean clone `proj21-ghost-pace-abf2d7c`执行 |
| D42 | calibration comparison输出`heldout_trace=true`容易被误读成已经运行heldout | 已修复；新producer记录`trace_role`并改名`heldout_authority_satisfied_if_required`，validator仅保留旧工件兼容；本轮仍没有heldout |
| D43 | comparison只导出candidate continuous相对Belady **ordinary** ceiling的差值，缺少主指标continuous-vs-continuous headroom | 已修复；保留ordinary数学上界门，同时单独导出continuous-vs-continuous描述性headroom；不把后者冒充硬上界 |
| D44 | decision trace只记录combined candidate score和state digest，不记录三专家分项/权重，难以解释RAG退化和学习shift | 未修复；Fast可由源码审计，Candidate前须加有界summary诊断，不能把1.3 GiB raw trace当默认可解释性接口 |
| D45 | connectivity-only单点`point_result.json`仍写`performance_claim_eligible=true`，而总报告正确写false | 未修复；本轮只以总层级`evidence_status/method`为准，独立引用单点会产生错误claim |
| D46 | 当前cost profile的`ssd_load`仅2个成功样本，P95统计很稀疏 | 保持证据限制；本轮净节省只消费recompute和CPU load，不据此声明SSD action性能 |
| D47 | v2 compiled-only单组热路径只拒绝`access_count`，可混入其他raw字段；布尔KV geometry也可因Python等值规则冒充整数 | 已修复；全部raw保护字段、陈旧recency、非严格整数geometry和不闭合weights均fail closed并有聚焦测试 |
| D48 | replay候选总字节不足时仍可能返回非空partial decision，依赖runner事后fallback | 已修复；policy在形成projection前核对released bytes，不足直接`ReplayError`且不提交Ghost |
| D49 | PACE native reproducer从raw signals重新计算tier，却未捕获生产实际消费的cached tier，陈旧缓存也可能“重放通过” | 已修复；diagnostic保存实际compiled state及其原始输入，native逐项验证raw→compiled→weights闭合，伪改tier拒绝 |
| D50 | 未绑定请求位置的状态默认`token_start=0`，可能被误作最前缀证据 | 已修复；编译合同新增严格`position_known`，未知位置不获得位置保护；native与合同显式携带该边界 |
| D51 | replay state digest只绑定量化权重和Ghost计数，未绑定完整fast/slow学习器、精确miss EWMA和Ghost条目身份 | 已修复；这些摘要只在feedback时增量维护，select只读取固定摘要，不扫描Ghost或完整历史 |
| D52 | diagnostic `snapshot()`计算active suffix时写回`dependent_count`，可能在候选payload形成后改变策略状态 | 已修复；snapshot改为只读局部值，PACE另保存上次编译实际使用的dependent count，summary/diagnostic不再改变victim语义 |
| D53 | LRU旁路的精确`(1,0,0)` blame被正权重归一化注入两个约`1e-12`伪损失 | 已修复；因果blame使用保零归一化，第一次聚焦测试捕获后源码修复重跑`3 passed` |
| D54 | `conda run ... python -`未转发heredoc stdin，命令exit 0但无JSON，容易被误记为成功微基准 | 已记录为无效测量；没有重跑该命令；后续另以`python -c`新命令取得完整JSON，二者不合并 |
| D55 | v2第三专家已消费frontier tier，内部snapshot键仍沿用历史`prefix_survival` | 已修复；v2统一为`prefix_frontier`，v1既有No-Go工件身份不改 |
| D56 | source microbenchmark的`core_lru`仅返回窗口首元素，不含PACE的类型/合同校验及事务proposal，倍数并非同工作量A/B | 已记录为测试层高风险局限；core/coordinator/replay分层报告，任何比值都不冒充系统吞吐 |
| D57 | source微基准是单次WSL2聚合测量，未绑核、未关闭GC、未保存逐样本向量，dirty结果若只写commit会丢失代码身份 | 已以`src+experiments` diff SHA补闭身份；只用于Fast便宜证伪，不用于稳定P95、原生延迟或吞吐claim |
| D58 | per-decision typed row把严格Mapping校验移出core后，core P95下降但每轮构造64个dataclass把成本转移到生产adapter | 候选通过11项聚焦测试；同命令coordinator mean/P95恶化`20.59%/15.39%`，已按guardrail撤销并以diff SHA证明精确恢复 |
| D59 | 把云端Ubuntu replay LRU P95的`3x=45.438 us`硬套到WSL2 synthetic core，混合了环境、层级和baseline语义 | 已纠正为高严重度基准缺陷；本地绝对值只作诊断，source必须同机同层配对，正式3x只在同云端canonical total-wall判断 |
| D60 | 云端容器的`lscpu/free`暴露宿主128线程/1 TiB，若不读cgroup会误报为run可用资源 | 已核对实际12 CPU quota、90 GiB RAM、0 swap、0–127迁移和双NUMA；后续manifest强制并列host/cgroup/affinity/NUMA |
| D61 | 请求顺序逐项绑定时，先到的块在后缀增长后没有重新编译frontier；selection和native diagnostic可消费陈旧tier | 已修复；批量绑定在完整order后统一编译，增量lookup在dependent bit-length跨`1/2/4/8`时刷新受影响逻辑块及其KV groups |
| D62 | D61的第一版修复在每次单块lookup后扫描全部request keys，会把长prefix元数据路径放大为`O(prefix²)` | 主Agent集成复核时拦截；改为批量回调一次`O(prefix)`、单块增量至多四个历史frontier边界，decision仍为`O(window)` |
| D63 | 单独出现`pace_recency_tier/pace_compiled_only`等compiled marker时可退回raw默认；低压LRU旁路也未验证被选行 | 已修复；任一compiled marker都进入严格合同，低压只验证LRU前`n`行并在全部通过后事务登记proposal，保持`O(n)` |
| D64 | 传入scheduler step的`on_access`使用该步做Ghost age，却不推进engine snapshot的`current_step` | 已修复为单调同步；迟到的较小step不倒退snapshot，也不重复消费Ghost |
| D65 | replay state digest漏绑pending access和已选victim的pressure/expert blame，未闭合的事务状态可能同digest | 已修复；digest加入完整pending access及有序selected、精确pressure和逐victim blame，规模受窗口/selected上限约束 |
| D66 | native reproducer只重算嵌套`pace_compiled_raw_state`，没有证明它与外层`PolicySignals`八个原始字段一致 | 已修复；逐字段类型和值闭合后才允许raw→tier→victim重现，任一内外矛盾fail closed |
| D67 | comparison validator分别允许新增identity/delta/gate字段，可能接受跨版本混搭的资格工件 | 已修复；只接受完整legacy、current或source-explicit三种精确形状，`trace_role`与heldout authority/continuous headroom必须同版本出现 |
| D68 | 历史`ghost-pace.v1`仍可被当前factory别名或source reproducer误构造成v2，污染旧No-Go身份 | 已修复；v1仅可读历史工件，新CLI构造和source重建均显式失败，不恢复旧路径 |
| D69 | 云端登录shell的base Python为3.12.4且无vLLM，若把它当实验环境会与项目Conda 3.12.13混淆；模型快照身份此前也未在本次环境审计中现场闭合 | 已核对实际执行器必须为`/root/miniconda3/envs/proj21-vllm`（torch 2.11.0+cu130/vLLM 0.23.0）；Qwen3-4B唯一snapshot revision、config和tokenizer SHA已闭合 |
| D70 | 状态文档首次填写v2完整commit时只依据短SHA手工扩写，得到不存在的40位值 | 在提交状态文档前由`git rev-parse HEAD`拦截并改为真实`053cfd1f...f230`；不存在的值从未commit或push |
| D71 | 首版云端配对脚本把Python module路径误写成带`/`的形式 | 本地`compile()`预检直接报SyntaxError，未发到云端、未产生样本；修正后重新计算脚本SHA |
| D72 | 首次云端v1命令从`policies`误导入实际位于`replay`的`LRUPolicy` | import阶段退出、尚未进入warmup/measure，判为无效run；修复唯一前提后只重跑一次并成功，不与无效run合并 |
| D73 | 云端v1/v2顺序单次配对中三条LRU P95自身漂移`+5.09%/-17.65%/-7.29%` | 结果只用于识别数量级gross Python回归；不作稳定P95、跨commit LRU性能或系统吞吐claim |
| D74 | source脚本只测steady-state select/rank，候选编译和request绑定在warmup前完成，未覆盖普通hit、ready、feedback及完整请求维护成本 | 明确继承D17证据缺口；core/coord/replay降幅不能替代canonical total-wall或原生goodput |

没有修改SSD、payload、allocator、ref、promotion或异步数据面。

## 9. 验证证据

```text
conda run -n proj21-vllm python -m pytest \
  tests/test_saver/test_core_learning_and_runner.py \
  tests/test_saver/test_core_executor_and_policy.py::test_policy_contract_preserves_none_for_unobserved_costs_and_lru_has_no_learning \
  tests/test_saver/test_core_metrics_and_runner.py::test_capacity_diagnostic_is_isolated_from_formal_command_and_gates \
  tests/test_saver/test_core_metrics_and_runner.py::test_metrics_expand_batched_policy_decision_and_feedback_counts -q
35 passed

conda run -n proj21-vllm python -m pytest tests/test_saver --collect-only -q
200 tests collected

python -m compileall -q src experiments scripts tests/test_saver
PASS

python scripts/check_module_boundaries.py
module boundaries: passed

python scripts/check_repository_hygiene.py
repository hygiene: passed

git diff --check
PASS
```

上述本地证据只证明接口、事务、snapshot恢复、确定性和门禁代码。Fast执行前修复比较器后
重跑同一聚焦集合仍为`35 passed`，并通过`compileall`、module boundaries、repository
hygiene和`git diff --check`。

PACE v2当前dirty工作树的源码Fast只执行受影响节点：第一次运行得到`2 passed, 1 failed`，由
D53的伪非零blame触发；修复后按原范围只重跑一次：

```text
conda run -n proj21-vllm python -m compileall -q \
  src/saver/scoring/pace_learner.py src/saver/engine/pace_eviction.py \
  src/integration/vllm/offloading/policy.py experiments/policy_replay \
  tests/test_saver/test_core_executor_and_policy.py \
  tests/test_saver/test_core_learning_and_runner.py
# exit 0

conda run -n proj21-vllm python -m pytest -q \
  tests/test_saver/test_core_executor_and_policy.py::test_policy_contract_preserves_none_for_unobserved_costs_and_lru_has_no_learning \
  tests/test_saver/test_core_executor_and_policy.py::test_pace_v2_compiled_hot_path_is_strict_and_transactional \
  tests/test_saver/test_core_learning_and_runner.py::test_policy_replay_v1_contract_is_deterministic_isolated_and_fail_closed
# 3 passed in 11.09s

git diff --check
# exit 0
```

D61–D68修复后只运行一次新增/直接受影响验证；没有benchmark、heldout或原生A/B：

```text
conda run --no-capture-output -n proj21-vllm python -m compileall -q \
  src/saver/engine/pace_eviction.py src/integration/vllm/offloading/policy.py \
  experiments/policy_replay/{policies,native_snapshot,contracts,evaluation}.py \
  tests/test_saver/{test_core_executor_and_policy,test_core_learning_and_runner}.py
# exit 0; wall 3.3089 s

conda run --no-capture-output -n proj21-vllm python -m pytest -q \
  <D61-D68的7个聚焦node，其中compiled fail-closed为10个参数实例>
# 16 passed in 12.11s; command wall 17.3120 s

git diff --check
# exit 0
```

当前修复后的`src+experiments` diff SHA为
`4b0e6a063de2f002af9804cc68f25611819aadcaef8f713118a65f0a1666d71f`；四个直接策略热路径
diff SHA为`4bf2d56ac3b3a709f856e855b8635edadd7d90d3ca32290b6a8f14e5d4fc9ccb`。这两项只绑定
dirty源码身份，不是性能改善证据。

计划中的64候选source microbenchmark第一次命令因D54没有执行Python正文：exit 0但stdout为空、
无JSON。它是**无效测量**，不证明P95、复杂度常数或任何性能改善；没有重跑该命令。

纠正后的独立命令改为`conda run --no-capture-output -n proj21-vllm python -c <literal-body>`，
仍固定64候选、单group、`n=1`、pressure `1.0`；core warmup/样本为`2,000/30,000`，生产
coordinator和logical replay各为`2,000/10,000`。`Luna-max` tester只执行一次，wall
`25.846913198 s`、exit 0、stderr为空，六组JSON和样本数完整：

| 路径 | LRU mean/P50/P95 (us) | PACE v2 mean/P50/P95 (us) | PACE/LRU mean/P50/P95 |
|---|---:|---:|---:|
| core | `0.0919 / 0.075 / 0.125` | `45.805 / 32.859 / 88.826` | `498.34x / 438.12x / 710.61x` |
| production coordinator | `0.493 / 0.334 / 0.527` | `108.200 / 80.501 / 212.526` | `219.37x / 241.02x / 403.28x` |
| logical replay | `0.706 / 0.698 / 0.918` | `62.253 / 48.462 / 121.236` | `88.14x / 69.43x / 132.07x` |

完整stdout JSON（单位`us`）：

```json
{"coordinator_lru":{"max_us":193.001,"mean_us":0.4932189,"p50_us":0.334,"p95_us":0.527,"samples":10000},"coordinator_pace_v2":{"max_us":3911.59,"mean_us":108.1995893,"p50_us":80.501,"p95_us":212.526,"samples":10000},"core_lru":{"max_us":79.063,"mean_us":0.09191643333333332,"p50_us":0.075,"p95_us":0.125,"samples":30000},"core_pace_v2":{"max_us":3682.959,"mean_us":45.8052497,"p50_us":32.859,"p95_us":88.826,"samples":30000},"identity":{"adapter_and_replay_samples":10000,"candidate_count":64,"core_samples":30000,"kv_groups":1,"pressure":1.0,"requested_victims":1},"replay_lru":{"max_us":65.241,"mean_us":0.7062752,"p50_us":0.698,"p95_us":0.918,"samples":10000},"replay_pace_v2":{"max_us":2747.369,"mean_us":62.2528554,"p50_us":48.462,"p95_us":121.236,"samples":10000}}
```

core P95相对历史参考`45.438 us`高`43.388 us / 95.49%`，但D59证明该参考跨越WSL/Ubuntu及
synthetic-core/replay两个层级，不能再作为上云硬门。上述相对倍数只暴露各层常数开销，尤其
D56的core LRU不是同工作量baseline；不能写成部署性能。

本地Material Passport：

- **Origin**：`experiment-agent/run`，2026-08-04，聚合结果`UNVERIFIED`（未做重复稳定性验证）；
- **Code**：`gzy@abf2d7c57fc92e535613905203f8ef2f59fa5f11` dirty；
  `src+experiments` diff SHA `c4ea37523da4bc9cac4cb7f35e5395ca96e210ebd25cfb42fe41f065cd4b0e5f`，
  四个直接热路径文件diff SHA `ceec37978d57d20c1d1ddcf6e4b45e3fa47dc33348ce17bac8c526a5a835946f`；
- **Environment**：WSL2 x86_64、Intel Core Ultra 9 185H、22 logical CPUs、Conda
  `proj21-vllm`、Python 3.12.13；
- **Output**：没有文件工件；完整stdout JSON由tester结果保留，未保存逐样本向量；
- **Evidence boundary**：只描述当前dirty源码在该WSL2 synthetic固定点的聚合耗时；不决定
  云端资格，也不证明GPU、有效上下文、goodput、吞吐、命中或正式平均延迟。

同一固定命令随后只评估了一次per-decision typed-row候选。它先通过三文件`compileall`、typed/
Mapping等价、事务、伪造拒绝等`11 passed in 14.98s`及`git diff --check`；测量wall
`25.050 s`、exit 0、stderr为空：

| 路径 | Mapping PACE mean/P50/P95 (us) | typed-row PACE mean/P50/P95 (us) | typed相对Mapping |
|---|---:|---:|---:|
| core | `45.805 / 32.859 / 88.826` | `18.189 / 14.503 / 27.470` | `-60.29% / -55.86% / -69.07%` |
| production coordinator | `108.200 / 80.501 / 212.526` | `130.483 / 105.410 / 245.240` | `+20.59% / +30.94% / +15.39%` |
| logical replay（代码未改） | `62.253 / 48.462 / 121.236` | `56.112 / 44.190 / 100.410` | `-9.86% / -8.82% / -17.18%` |

完整typed-row stdout JSON（单位`us`）：

```json
{"coordinator_lru":{"max_us":38.731,"mean_us":0.3273659,"p50_us":0.312,"p95_us":0.36,"samples":10000},"coordinator_pace_v2":{"max_us":2546.246,"mean_us":130.482829,"p50_us":105.41,"p95_us":245.24,"samples":10000},"core_lru":{"max_us":22.984,"mean_us":0.09287353333333333,"p50_us":0.085,"p95_us":0.119,"samples":30000},"core_pace_v2":{"max_us":1121.048,"mean_us":18.18881663333333,"p50_us":14.503,"p95_us":27.47,"samples":30000},"identity":{"adapter_and_replay_samples":10000,"candidate_count":64,"core_samples":30000,"kv_groups":1,"pressure":1.0,"requested_victims":1},"replay_lru":{"max_us":131.424,"mean_us":0.7490039,"p50_us":0.598,"p95_us":1.028,"samples":10000},"replay_pace_v2":{"max_us":2431.33,"mean_us":56.1118744,"p50_us":44.19,"p95_us":100.41,"samples":10000}}
```

候选代码绑定`src+experiments` diff SHA
`c7462598bb26a9847dc47daf326b21be1fc31dce1423a161678ea468ef1f48f9`及四个热路径diff SHA
`2441af543ac1a524a97126084f736c8852ef22a2218e1cec3d48c2a1481c826b`。core本身的固定字段扫描
有效，但生产每次decision重建64个带hash校验的dataclass使adapter净变慢；同时未修改的replay
漂移显示WSL单次测量噪声不可忽略。该per-decision表示候选已撤销，撤销后两个源码diff SHA精确
恢复为`c4ea...b0e5f`和`ceec...946f`；这是本地实现No-Go，不是云端/原生性能结论。

为纠正D59/D60，另做一次不写远端的云端环境审计：

| 维度 | 本地source环境 | 云端目标环境 | 对证据的影响 |
|---|---|---|---|
| OS/虚拟化 | WSL2 kernel 6.18，`systemd-detect-virt=wsl` | Ubuntu 22.04.5、kernel 5.15、Docker | 调度、时钟和系统调用尾延迟不可横比 |
| CPU | Core Ultra 9 185H，22 logical CPUs可用 | Xeon Platinum 8352V，宿主128线程/双NUMA；cgroup配额12 CPU且可跨0–127迁移 | 单线程频率、cache/NUMA、迁移噪声均不同 |
| RAM/swap | 15 GiB RAM、4 GiB swap、单内存节点 | cgroup 90 GiB、0 swap；宿主1 TiB、双NUMA | `free`不是容器可用量，内存压力和fault行为不同 |
| GPU | source命令未使用GPU | RTX 4090 24 GiB、driver 595.58.03，审计时0% util | source不能证明GPU、模型或吞吐 |
| Python栈 | 登录shell Python 3.13.12；项目Conda为Python 3.12.13、torch 2.11.0+cu130、CUDA 13.0、vLLM 0.23.0 | base Python 3.12.4且无vLLM；项目Conda绝对路径为Python 3.12.13、torch 2.11.0+cu130、CUDA 13.0、vLLM 0.23.0 | 命令必须显式进入同名项目env；栈相同仍不消除硬件/调度差异 |
| 模型/tokenizer | source命令不加载模型，不能提供模型证据 | Qwen3-4B唯一snapshot revision `1cfa9a7208912126459214e8b04321603b3df60c`；config SHA `8ba006f7...f8a`，tokenizer config SHA `d5d09f07...101` | source层不得声称模型收益；canonical/native必须绑定这三个身份而非模型名字符串 |
| 文件系统 | WSL虚拟磁盘`/dev/sdd`上的ext4 | `/root/autodl-tmp`为`/dev/md127`上的XFS数据盘 | SSD/metadata/fault时延不可横比；本轮source不测SSD，原生运行必须固定数据盘路径 |
| Git | v2源码checkpoint `053cfd1`；既有WSL数字仍绑定提交前dirty diff SHA | clean v1 clone `gzy=origin/gzy=abf2d7c`；旧常驻树`5a1727a`脏且落后121提交 | v2上云必须新clean clone，旧树不可复用；不得把旧WSL数字重绑到checkpoint |

因此source微基准的合法用途收紧为“同一机器、同一层、同一命令的实现对照”。模型revision、
trace、KV geometry、GPU和负载生成只会在后续canonical/native固定点进入；即使云端source通过，
也不能提前写有效上下文或吞吐收益。

### 云端同环境source配对

保留v1 clean clone `abf2d7c`，另建detached clean clone
`/root/autodl-tmp/proj21-ghost-pace-v2-053cfd1`。两侧使用相同脚本字节
`experiments/pace_source_pair_20260804.py`，SHA
`fe49bc86b2919c972252cec1937bc66d9ee7bcf5d50e8276bf5ab7943e1ae8e3`，固定项目Conda、
`PYTHONHASHSEED=0`、`taskset -c 0`、64候选、单group、`n=1`、pressure 1.0、warmup 2,000、
core 30,000 samples、coordinator/replay各10,000 samples，测量期关闭GC。D71/D72均在有效
样本前失败；只有修正脚本的一次v1和一次v2输出有效，两仓库运行后仍clean。

| 层 | v1 LRU/PACE P95 (us) | v2 LRU/PACE P95 (us) | PACE P95降低 |
|---|---:|---:|---:|
| core | `0.216 / 1569.887` | `0.227 / 83.365` | `94.690%` |
| production coordinator | `1.496 / 4812.965` | `1.232 / 221.149` | `95.405%` |
| logical replay | `2.071 / 901.451` | `1.920 / 330.788` | `63.305%` |

PACE mean/P50/P95分别从v1的`1412.955/1350.472/1569.887 us`、
`4329.120/4301.494/4812.965 us`、`808.411/763.691/901.451 us`降至v2的
`76.699/79.569/83.365 us`、`207.402/211.584/221.149 us`、
`307.365/313.081/330.788 us`。这排除了“v2比v1仍有gross Python回归”，但D56/D73/D74使
绝对P95和降幅只能是source诊断：v2 core使用其生产compiled合同，v1使用其生产raw合同；
request绑定/编译在测量外，且没有模型、GPU、trace、命中或吞吐。

v1 stdout JSON：

```json
{"coordinator_lru":{"max_us":36.62,"mean_us":1.3694401,"p50_us":1.228,"p95_us":1.496,"samples":10000},"coordinator_pace":{"max_us":8595.499,"mean_us":4329.1204571,"p50_us":4301.494,"p95_us":4812.965,"samples":10000},"core_lru":{"max_us":3.892,"mean_us":0.20839236666666666,"p50_us":0.208,"p95_us":0.216,"samples":30000},"core_pace":{"max_us":4299.31,"mean_us":1412.9554126666665,"p50_us":1350.472,"p95_us":1569.887,"samples":30000},"identity":{"adapter_and_replay_samples":10000,"affinity":[0],"benchmark_contract":"pace-source-64-v1v2-paired-2026-08-04","candidate_count":64,"commit":"abf2d7c57fc92e535613905203f8ef2f59fa5f11","core_samples":30000,"gc_disabled_during_samples":true,"kv_groups":1,"policy_id":"ghost-pace.v1","pressure":1.0,"pythonhashseed":"0","requested_victims":1,"selection_contract":"fixed_physical_window_logical_group_score_exact_physical_n","warmup":2000},"replay_lru":{"max_us":36.747,"mean_us":2.0545367000000003,"p50_us":2.014,"p95_us":2.071,"samples":10000},"replay_pace":{"max_us":3372.24,"mean_us":808.4113540000001,"p50_us":763.691,"p95_us":901.451,"samples":10000}}
```

v2 stdout JSON：

```json
{"coordinator_lru":{"max_us":13.829,"mean_us":1.0853904,"p50_us":1.062,"p95_us":1.232,"samples":10000},"coordinator_pace":{"max_us":2492.12,"mean_us":207.4024086,"p50_us":211.584,"p95_us":221.149,"samples":10000},"core_lru":{"max_us":3.355,"mean_us":0.21275223333333332,"p50_us":0.21,"p95_us":0.227,"samples":30000},"core_pace":{"max_us":2640.379,"mean_us":76.6990157,"p50_us":79.569,"p95_us":83.365,"samples":30000},"identity":{"adapter_and_replay_samples":10000,"affinity":[0],"benchmark_contract":"pace-source-64-v1v2-paired-2026-08-04","candidate_count":64,"commit":"053cfd1f70a48295546a4e21639045018708f230","core_samples":30000,"gc_disabled_during_samples":true,"kv_groups":1,"policy_id":"ghost-pace.v2","pressure":1.0,"pythonhashseed":"0","requested_victims":1,"selection_contract":"fixed_physical_window_feedback_compiled_tier_linear_exact_physical_n.v2","warmup":2000},"replay_lru":{"max_us":16.849,"mean_us":1.8135055,"p50_us":1.873,"p95_us":1.92,"samples":10000},"replay_pace":{"max_us":2638.603,"mean_us":307.3651933,"p50_us":313.081,"p95_us":330.788,"samples":10000}}
```

云端Material Passport：

- **Data**：canonical access SHA `422ace7f...a688b`，manifest SHA
  `330274b4...fba8`，oracle SHA `68b68bac...3fb`；成本校准trace为同参数重建且逐字等于旧固定
  SHA `30295e86...b45`；
- **Code**：clean `gzy@abf2d7c57fc92e535613905203f8ef2f59fa5f11`，原云端旧脏树未改；
- **Environment**：Ubuntu 22.04、RTX 4090 24 GB、driver 595.58.03；显式项目Conda
  `/root/miniconda3/envs/proj21-vllm`为Python 3.12.13、torch 2.11.0+cu130、vLLM 0.23.0；
  base Python无vLLM，不是运行环境；
- **Model**：Qwen3-4B snapshot revision `1cfa9a7208912126459214e8b04321603b3df60c`，
  config SHA `8ba006f7...f8a`、tokenizer config SHA `d5d09f07...101`；source诊断不加载模型；
- **Operation**：先以480×4096、1 RPS低压固定trace运行connectivity-only SAVER/LRU pair刷新
  action cost；再以455 blocks、`logical_production_bounded`运行一次LRU、Ghost-PACE v1和
  bounded Belady calibration replay，随后三份analyze及source-first compare；
- **Cost outputs**：原生总报告 SHA `699b854c...7875`，104条samples SHA
  `f7f63fc3...cb3a`，profile SHA `84ea511e...a83c`；recompute/CPU/SSD load/SSD store P50分别
  `1202.045 / 215.898 / 2072.698 / 3120.614 us`每物理逻辑块；
- **Replay manifests**：LRU `e7e160d2...79e3`，Ghost `752112e7...1221`，Belady
  `5141e22f...32bc`；
- **Evaluations**：LRU `521e7a04...1f39`，Ghost `0e4a49a7...049a`，Belady
  `8e90f48d...4357`，comparison `887522d1...d88a`；
- **Artifact root**：`/root/autodl-tmp/ghost-pace-fast-abf2d7c`。raw decision trace仍保留，
  没有heldout、repeat或原生策略A/B工件。

## 10. Fast结果与停止判定

| gate | 结果 | 证据 |
|---|---|---|
| identity/capacity/mode/cost | PASS | clean `abf2d7c`、455 blocks、bounded、profile `84ea...a83c` |
| fallback/source semantics | PASS | fallback 0，三策略source reproduction稳定 |
| 连续prefix至少`+0.25pp` | PASS（极窄） | `+0.251465pp / +4,944 tokens` |
| total-wall P95不超过LRU 3x | PASS | `2.881232 ms / 1.411612 ms = 2.041x` |
| logical net saved严格高LRU | **FAIL** | `-44.061103 s` vs `+4.317882 s`，差`-48.378986 s` |
| heldout/native资格 | FAIL BY DESIGN | Fast No-Go，未运行且不得运行 |

增量成本分解：

- avoided recompute增加`0.371432 s`，CPU load成本增加`0.066712 s`，所以新增连续prefix毛收益
  只有`0.304719 s`；
- decision total wall增加`48.683705 s`；其中select增加`44.644285 s / 91.70%`，其余
  context/apply/feedback合计增加`4.039420 s`；
- select mean/P95由LRU `13.295/15.146 us`升到Ghost `932.998/1195.696 us`；
- total wall mean/P95由LRU `1.371/1.412 ms`升到Ghost `2.397/2.881 ms`。

因此`ghost-pace.v1`固定为Fast No-Go，不进行Candidate repeat、heldout或原生A/B，也不追加
seed、rate、8192或容量点。

## 11. 下一版改革：反馈编译的Prefix-Frontier PACE

目标不是删除在线学习，而是把学习从每次eviction的浮点重计算改成反馈时编译的保护状态：低
压力保持LRU近似成本，高压力/高churn才让Ghost学习改变保护tier；同时把主信号从散点reuse
收紧为当前已观测的prefix首断点和连续后缀生存价值。公开算法名继续是“Ghost引导的负熵正则
乘法权重更新”，不称完整FTRL-Proximal。

### Fast源码阶段（聚焦正确性闭合，本地证据边界已纠正）

当前已修改文件和职责：

| 文件 | 靶向修改 |
|---|---|
| `src/saver/scoring/pace_learner.py` | 权重只在Ghost recall事务更新；编译17个pressure bin和0–15 tier；逐decision不再做多轮`log1p`、窗口归一化或median |
| `src/saver/engine/pace_eviction.py` | compiled-only常见`n=1`单扫；低churn LRU旁路；保留pending proposal与每逻辑块一次commit；raw/compiled严格闭合 |
| `experiments/policy_replay/policies.py` | 同义实现当前已观测prefix-frontier；phase/scenario仍只供事后切片，缺失生产信号保持`None` |
| `experiments/policy_replay/native_snapshot.py` | 独立恢复新bank/tier/frontier状态，核对生产实际compiled输入并逐decision重现 |
| `experiments/policy_replay/evaluation.py` | 已修复D42/D43报告命名与continuous Belady headroom，不改变冻结Fast阈值 |
| `tests/test_saver/test_core_learning_and_runner.py`及直接策略测试 | 事务、无未来、relabel、窗口、n=1/n>1、chain首断点、复杂度和source重现 |

复杂度与状态预算：

- 输入仍是`max(64,4*n)`物理LRU窗口，不能读窗口外resident来选victim；时间和临时空间
  `O(window)`，常见`n=1`只做一次线性扫描；
- 全局专家权重和pressure bank为常数规模，Ghost registry继续有硬上限；不新增ARC式全resident
  shadow、full scan或未来next-use；
- prefix-frontier只能由已经到达的token位置、当前resident链、成功ready/eviction反馈推导，
  不能读取请求未来长度、phase、scenario、tenant类别或oracle；
- WSL source microbenchmark已完成并记录，但D56/D57/D59使其只能诊断Python常数，不能用云端
  LRU派生的`45.438 us`跨环境卡资格；
- per-decision typed row虽将core P95降至`27.470 us`，却使coordinator P95升至`245.240 us`，
  已撤销；它证明下一步若再压缩表示，必须由feedback状态长期持有，不能逐decision重建；
- 云端环境/cgroup、v2源码checkpoint及v1/v2同机source配对已闭合；配对排除相对v1的gross
  Python回归，但不提供吞吐/上下文claim；下一步才按独立Go刷新新commit成本并运行一次同云端
  canonical Fast。正式`3x`仍只由该canonical total-wall门判定。

### 新Fast

只有同机source没有gross Python回归且聚焦正确性通过，才在新clean commit刷新一次同参数低压
action cost，并登记一次相同canonical calibration：480×4096、suffix128、output32、high-burst、seed42、455
blocks、bounded窗口，baseline仍为LRU，bounded Belady仍只作oracle。继续条件保持不变：

1. 连续prefix至少`+0.25pp`；
2. `net_prefix_saved`严格高于LRU；
3. total-wall P95不超过LRU`3x`；
4. fallback 0、source semantic稳定、身份一致；
5. shift/adapt/recall和migration/RAG不能再由普通散点命中掩盖连续prefix失败。

任一失败仍立即No-Go，不追加矩阵。

### Candidate与Release

新Fast全部通过后才重复同一固定点一次并冻结source/config/semantic SHA，再申请单独heldout Go；
heldout通过后才补D14 native authority并申请原生策略A/B。原生决策顺序仍是代表性输出正确、
完整payload真实GPU load、物理连续prefix命中、有效上下文容量边界、confirmed goodput/吞吐，
最后报告访问延迟。允许1–3x策略决策变慢换取显著前三项收益，但逻辑proxy不能替代原生结论；
goodput搜索、容量搜索、完整消融及最终矩阵仍分别需要书面Go。
