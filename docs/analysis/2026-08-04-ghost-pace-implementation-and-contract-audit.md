# Ghost-PACE策略改革实现与合同审计

日期：2026-08-04
实现起点：`gzy@d2c89d79b3586bfb496be5e4bf27c8a1ba2e4f4b`
证据级别：本地实现与聚焦正确性；没有运行calibration、heldout、原生A/B、goodput或容量搜索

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

但当前还不能声明命中、上下文或吞吐提升。逻辑Fast尚未运行；原生有效上下文倍数、confirmed
goodput和物理连续prefix命中仍为`N/A`。`decision_cpu_ns`继续只表示selection wall elapsed；
新合同另记录total wall并用于成本代理和3x guardrail。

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

连续prefix价值不是散点block hit。生产prefix-survival专家使用首次观测位置、已观察dependent、
shared degree和完整性保护更靠前、能解锁更长后缀的块；逻辑回放只能同义观测位置和完整性，
不能伪造另外两项。reuse-density专家处理稳定热点；
recency专家保留低压力安全性。Ghost recall只惩罚实际支持错误eviction的专家。

风险是Ghost收益仍稀疏：未被再次访问的eviction无法获得有监督结论。当前只做censor和先验
回归，不伪造负样本；是否适应得足够快必须由cold/learn/shift/adapt/recall分段结果判断。

### P3：Python热路径

新路径消除了旧八维特征和full-resident扫描，但仍有归一化、三个专家分数、字典和确定性
weighted selection。复杂度合规不等于常数便宜。项目接受显著主指标收益换取至多3x total-wall
P95；超过3x立即停止。逻辑`decision_total`覆盖context/select/apply/eviction feedback，但不含
普通hit和无eviction access上的全部策略维护，因此它只是decision guardrail；完整开销最终由
原生goodput/吞吐与profiling判断。

### P4：跨tier协调

victim和store/load/backing仍由两个learner拥有。当前Ghost recall会继续进入轻量action
feedback，避免完全割裂，但首个Fast保持相同准入/backing合同，不能同时改缓存人口后再把收益
归因给replacement。TinyLFU或新的pressure admission必须另开冲刺。

## 5. 哪些信号可能预测未来连续prefix复用

以下是根据冻结[v3场景机制](../../src/runtime/adaptive_trace.py)和当前可观测输入做的机制审计，
不是尚未运行的PACE结果。`phase/scenario/reuse_intent/tenant`只用于事后切片，策略本身不可读。

| 阶段 | 此时真正可用的预测信号 | PACE应有行为 | 主要风险 |
|---|---|---|---|
| cold_start | prefix位置、完整性、当前LRU顺序；几乎没有可信reuse/Ghost历史 | 用prefix-survival保护能解锁长后缀的早期块，并保留recency保险 | 高压先验可能在未学习时选错；不能把场景标签当冷启动提示 |
| learn | 已发生exact repeat、access/reuse count、首批成功ready后的Ghost recall；生产另有请求完成后的dependent | fast bank开始惩罚造成短期recall的专家，reuse-density权重可增长 | feedback稀疏且延迟，逻辑回放不能伪造生产dependent |
| shift | miss EWMA上升、新工作集recency；生产请求完成后可得到新父链；旧frequency/slow记忆开始过时 | 高压bank和fast memory快速转向新prefix，slow bank只作稳定器 | occupancy几乎总满，单独使用它没有辨识力；旧热度会拖慢转向 |
| adapt | 新工作集重复、dependent、Ghost regret都已积累 | fast/slow合成：前者跟随，后者降低抖动 | 如果Ghost registry溢出或recall太晚，更新被censor |
| recall | 旧key真实再访问、旧reuse历史、Ghost年龄与blame | Ghost loss直接惩罚当初支持错误eviction的专家，slow memory帮助恢复A类模式 | 未recall不能当正确eviction；超时只能记未知，不能奖励 |

六类场景的可预测结构并不相同：

| 场景 | 合法且可能有用的在线信号 | 不可直接使用/当前缺口 |
|---|---|---|
| RAG热文档迁移 | 早期token位置、重复块；生产另有完成请求的dependent链和shared degree | 文档/检索类别标签不可读；逻辑Fast不能评估后两项，相似查询也不保证逻辑block相同 |
| conversation | 早期prefix、连续turn父链、session内recency、旧turn Ghost recall | session ID不可读；逻辑回放无法看到同时active的共享请求 |
| agent分支/重试 | shared system前缀、branch前部位置、重试reuse、Ghost regret | Agent Step Graph和未来tool计划属于未来信息，KVFlow式预取不可照搬 |
| code scan | 目录局部性留下的recency/dependent、scan造成的高miss churn | 文件/目录标签不可读；顺序扫描可能制造伪dependent，需看分段退化 |
| multi-tenant干扰 | 每个内容自身的reuse/recency、压力上升、生产shared degree | tenant ID不可读，因此PACE不能声称公平性或tenant隔离收益 |
| cold-hot migration | miss EWMA识别A→B压力，fast bank跟B，slow/Ghost帮助B→A recall | 逻辑arrival不含真实并发/active ref/queue；这是最关键但仍非原生的适应性筛选场景 |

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

- `src/saver/scoring/pace_learner.py`：共享候选、三专家评分、压力bank、fast/slow负熵正则
  乘法更新、Ghost censor/overflow审计、确定性`O(window)` weighted selection、snapshot恢复；
- `src/saver/engine/pace_eviction.py`：固定物理窗口内按逻辑content分组评分、精确物理victim数、
  pending proposal、每逻辑块一次成功删除commit和delayed recall；
- `experiments/policy_replay/policies.py`：同核`ghost-pace.v1`离线adapter；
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
| D35 | `reuse-density`使用`max(access_count,reuse_count)`，正常关系下显式reuse永远被access支配，首访scan对象获得过度保护 | 已修复；确认reuse为主、重复access仅0.10健壮性项；同年龄/位置首访与复用排序测试闭合 |
| D36 | 三专家snapshot只记录算法名，评分公式变化缺少独立身份 | 已修复；生产/replay/native共同绑定`pace.recency-reuse-prefix.v2.confirmed-reuse-primary`并拒绝不一致重放 |
| D37 | comparison把`heldout_trace`作为calibration硬门，导致Fast即使其余全通过也永远不合格 | 已修复；calibration不需要heldout authority，heldout仍须完整source/preregistration闭合 |
| D38 | calibration `compare` CLI强制伪造heldout专用参数，且只在heldout重新执行三策略decision semantics | 已修复；参数按角色条件必需，CLI对calibration/heldout都执行三方source reproduction |
| D39 | source reproducer把cost profile传给明确拒绝成本输入的`ghost-pace.v1`构造器 | 已修复；PACE按无成本策略重建，成本只用于三方evaluation代理 |
| D40 | 冻结cost profile绑定`02831a5c`，当前回放身份为`d2c89d79`及未提交策略改动，严格commit闭合会在analyze前拒绝 | 未修复；虽两commit之间只有文档变更，也不得静默改写profile身份；须刷新当前身份成本画像，或另行设计并批准明确不合格的继承proxy合同 |
| D41 | 云端常驻仓库停在`5a1727a`、落后远端且有10个历史修改和两个`.orig`文件 | 已隔离；不reset/stash/覆盖该树，当前checkpoint推送后另建独立clean clone执行 |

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

这只证明接口、事务、snapshot恢复、确定性和门禁代码，不证明性能改善。

Fast执行前修复比较器后重跑原聚焦集合：`35 passed`，并通过对应`compileall`与
`git diff --check`。这覆盖calibration CLI不再要求heldout参数；尚未运行任何回放性能点。

## 10. Fast → Candidate → Release计划

### Fast

固定不变：480×4096、suffix128、output32、high-burst、seed42、455 blocks、bounded物理窗口、
同一cost profile；baseline为bounded LRU。只运行一次`ghost-pace.v1`和source-first analyze/
compare，不运行heldout。

继续条件必须同时满足：

1. 连续prefix hit rate至少比LRU高`0.25pp`；
2. logical proxy net saved严格高于LRU；
3. eviction-decision total-wall P95不超过LRU `3x`；
4. fallback为0、semantic repeat稳定、普通命中不超过bounded Belady ordinary ceiling；
5. cold/learn/shift/adapt/recall和六场景中没有无法解释的严重退化。

任一失败即No-Go，不加seed、rate、8192、容量点，也不恢复旧ARC路径绕过。

### Candidate

只有Fast通过才重复同一固定点一次，冻结policy source/config/semantic SHA，并检查Ghost recall
密度、censored/overflow、压力分布和专家权重是否真的发生可解释shift。随后申请单独heldout
Go；heldout只跑LRU、bounded Belady和冻结PACE，禁止调参。冻结比较器在heldout继续要求
连续prefix至少`+0.25pp`且逻辑净节省严格高于LRU，不提前运行原生A/B。

### Release

heldout通过后先补D14 native authority并复核已冻结的D15 selector，再做同trace/arrival/resource/
model/geometry/`--workload-gpu-blocks`的原生固定A/B。原生顺序是：代表性输出正确、完整
payload真实GPU load、物理连续prefix命中、有效上下文容量边界、confirmed goodput/吞吐，
最后报告访问延迟。允许1–3x策略决策变慢换取显著前三项收益，但不能用逻辑proxy替代它们。

最终候选才运行Release门禁和完整受影响数据面资格；goodput搜索、容量搜索、完整消融及最终
矩阵仍分别需要书面Go。
