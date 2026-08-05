# 第一次策略层优化尝试复盘：Ghost-PACE v1–v12

> 状态：阶段终结报告。Ghost-PACE v1–v12均已冻结；本文只总结诊断、收获、失败原因和下一阶段
> 改革边界，不授权repeat、v13、heldout、原生A/B、goodput、容量搜索或参数矩阵。

## 1. 结论先行

第一次策略层优化没有产出可进入heldout的候选，但完成了一次有价值的系统性证伪：

1. 在线学习确实可以改变淘汰决策，v1、v3、v4和v6也曾在冻结逻辑回放中增加连续prefix命中；
2. v1–v12逐步闭合了Ghost追责、三态首缺口反馈、请求链事务、精确专家责任、双侧反事实、压力
   适应、生产/回放同义和有界热路径；
3. 后半程失败已经不能简单归因于“没有路由”或“Python超过3倍”：v8以后多数版本能在速度
   guardrail内广泛改选victim，却没有形成显著连续prefix收益；
4. 根瓶颈是策略结构仍在“LRU整套方案”和“一个手工整套方案”之间轮转。学习器只能在已有方案
   中选择，无法把多个弱但互补的候选级信号组合成新的淘汰顺序；
5. 事实LRU轨迹中的13,219个后续召回victim只有104个真正成为请求首缺口。主目标反馈过于稀疏，
   一跳AUC/oracle又不能代表改选后的滚动resident闭环；
6. 因此按v12预登记停止条件终止整条渐进微改革路线，禁止`ghost-pace.v13`式继续调horizon、tier、
   权重、学习率或Ghost容量。下一步只能进行结构级candidate-local在线排序审计。

这不是原生性能结论。全部Fast数字均来自固定逻辑回放及明确标注的外部成本代理，不能冒充GPU
命中、有效上下文扩展倍数、goodput或吞吐提升。

## 2. 固定基线、目标和证据边界

### 2.1 冻结校准点

- 模型：Qwen3-4B，revision `1cfa9a7208912126459214e8b04321603b3df60c`；
- 输入：480请求，每请求4096 context tokens、128 suffix tokens、32 output tokens；
- 总eligible prefix：`1,966,080` tokens；
- block：16 tokens；容量：455 blocks / `1,073,479,680` bytes；
- 模式：`logical_production_bounded`，生产一致的64逻辑块LRU候选窗口；
- access SHA：`422ace7f2188d8f088d3f26430aa3b6a710361afba48461208a3034be25a688b`；
- 冻结LRU authority SHA：`97d063b691e848cf909ff9f573d354d937d3bbd35b8c4946df6738b8ba2f33f8`；
- 冻结LRU普通/连续prefix：均为`1,168,704 / 59.443359375%`；
- 冻结LRU decision total-wall：`55.131961296 s`，P95 `1.295734 ms`；
- 冻结LRU外部逻辑成本代理净节省：`16.774036394 s`。

纯LRU实现、可见回放语义和固定输入没有变化，因此v9以后均继承authority，没有重复运行LRU、
Belady或cost。

### 2.2 当时的Fast门与当前优先级解释

当时Fast要求同时满足：

- 连续prefix相对LRU至少`+0.25 pp`；
- 冻结外部成本下净节省严格高于LRU；
- fallback为0，decision total-wall P95不超过LRU `3x`；
- 64块窗口、`O(window)`、状态有界、无未来泄漏、生产/回放同义。

用户当前优先级进一步明确为：有效上下文扩展倍数、吞吐 > 连续prefix/缓存命中 > 平均访问延迟，
显著主指标收益可以接受`1–3x`速度退化。按该优先级重新解释，本阶段结论仍不需要翻案：v1虽达到
`+0.251465 pp`，但只是刚越过旧门槛，没有原生上下文或吞吐证据，收益幅度不足以交换其巨大额外
开销；v3/v4/v6低于最小连续门，v2/v5/v9/v10退化，v8/v11/v12为零收益。v7曾被source成本门
提前拒绝，但v8完成了等价降本并在完整Fast中证明其选择逐次等于LRU，因此也没有恢复v7的理由。

## 3. v1–v12逐版结果

| 版本 | 核心改革 | 冻结证据 | 裁决与直接经验 |
|---|---|---|---|
| v1 | 第一版Ghost引导在线学习；多维动态评分与压力bank | continuous `+4,944 / +0.251465 pp`；P95 `2.041x`；净节省低LRU `48.378986 s` | 证明在线策略能越过LRU，但Python多字典/浮点评分过重，质量增幅又太小 |
| v2 | 把动态反馈编译成整数tier和单扫窗口 | ordinary `+13,072`，continuous `-992 / -0.050456 pp`；净节省低`5.039932 s` | 降本成功；首次明确普通scatter hit会污染主目标 |
| v3 | 修复长上下文frontier过早归零 | ordinary `+13,184`，continuous `+3,440 / +0.174967 pp`；净节省低`7.196160 s` | 长上下文尺度修复有效但不足；不再继续调同一位置tier |
| v4 | Prefix-Break `true/false/unknown`三态反馈、censor和反馈ledger | target通过；full continuous `+3,920 / +0.199382 pp`；净节省低`5.544790 s` | 学习目标开始直接对齐首缺口；局部靶点不能代替全局双门 |
| v5 | PCCL匿名请求链credit，terminal事务提交 | ordinary `+10,640`，continuous `-608 / -0.030924 pp`；P95 `1.186639x`；净节省低`8.992175 s` | 事务正确但贡献比例blame仍模糊；正确提交不等于正确归责 |
| v6 | 两个真实proposal、精确责任Ghost、selected/applied闭合和压力漂移 | ordinary `+3,888`，continuous `+1,312 / +0.066732 pp`；P95 `1.180624x`；净节省低`14.919809 s` | 责任基本闭合，但增益只来自multi-tenant，proposal质量不足 |
| v7 | 已完成请求的`prefix_hit/scatter_hit`角色utility | replay选择mean `99.614 us`，超过当时`39.564 us`可行上界约`2.52x`，未跑canonical Fast | 因果信号实现过重；随后由等价v8继续验证质量 |
| v8 | 删除逐候选wrapper、dict、rank map和死状态，等价压缩v7 | replay mean `31.647 us`；P95 `1.047487x`；49,381次选择逐次等于LRU；净节省低`3.455186 s` | 热路径可显著降本；block-event衰减在长请求中早于真实复用机会归零 |
| v9 | 用完成request-chain generation替代block-event时钟 | 与LRU大量分歧；continuous `-2,624 / -0.133464 pp`；净节省低`5.677971 s` | 信号已路由且改变滚动resident，但方向错误，瓶颈转为目标/信号质量 |
| v10 | 已完成prefix频度；selected Ghost与alternative resident shadow双侧相对loss | ordinary `-512`，continuous `-2,624`；净节省仅`1.679260 s`，低LRU `15.094776 s` | “发生过多少次prefix hit”不能预测未来能贡献多少连续prefix |
| v11 | MPC事务化已观测边际prefix覆盖 | continuous与LRU相同；ordinary仅`+112`个scatter tokens；P95 `1.131294x`；净节省低`6.894063 s` | 一跳oracle强信号没有转化为滚动闭环收益，确立D179 |
| v12 | 精确完成代次的自身及最多4个上游链锚recency | ordinary/continuous都与LRU相同；P95 `1.493768x`；净节省`-2.791262 s`，低LRU `19.565298 s` | 高一跳AUC仍不能穿越factual-victim/survivor反事实缺口；整条路线终止 |

所有No-Go都停在预登记阶段：没有通过增加seed、rate、8192、换容量、恢复旧路径或提前看heldout
绕过失败。

## 4. 四个演进阶段

### 4.1 v1–v3：先证明“能超过LRU”，再暴露目标错位

v1证明Ghost和在线权重能够改变淘汰并略微增加连续prefix，但评分路径成本极高。v2把学习状态编译
成轻量tier后，普通命中继续增加、连续prefix却转负，说明只优化普通对象hit会把首缺口之后的
scatter误计为收益。v3修复长上下文frontier后找回部分连续增益，但幅度仍不足。

这一阶段的核心收获不是某个具体tier，而是将主指标从普通命中纠正为连续prefix，并建立“先看
首缺口，再看散点”的评价顺序。

### 4.2 v4–v6：把反馈、事务和责任做正确

v4把反馈改为首缺口三态；v5让整条请求链在terminal边界原子提交；v6进一步用两个真实proposal和
精确一热责任替代模糊贡献比例。到v6为止，“哪次淘汰实际执行、哪个专家应被惩罚、失败或未知时
是否删失”已经基本闭合。

但质量没有随正确性同步增长。v5甚至连续退化，v6增益又只集中于multi-tenant。这证明反馈合同
正确只是必要条件；如果被选择的proposal本身与连续prefix目标不对齐，学习器无法制造收益。

### 4.3 v7–v9：让因果信号真正生效，并把速度问题与质量问题分离

v7用已完成请求角色构建更直接的prefix utility，但热路径太重；v8完成等价降本后，速度已接近
LRU，两个proposal却完全不分歧。根因是按block event衰减：一次长请求尚未结束，utility已经跨过
多个epoch并归零。v9改用request-chain generation后，策略终于大范围偏离LRU，却只在shift/recall
和multi-tenant产生负差。

因此从v9开始，主诊断正式从“信号是否路由、代码是否太慢”转为“信号是否预测未来连续prefix”。

### 4.4 v10–v12：逐层增强因果价值，最终证明一跳证据不足

v10加入双侧反事实并由频度描述历史复用；v11改为更贴近主目标的边际prefix support；v12再尝试
请求链锚时序。三者分别解决频度、连续价值和上游链时序问题，但滚动结果仍退化、持平、持平。

尤其是v11前的一跳审计中，`prefix_support_total`在冻结LRU窗口达到`97.610%` oracle tie，
12,535个窗口严格优于LRU、0个更差，全部phase/scenario切片也更好；v11闭环却连续收益为零。
v12的链锚信号在104个事实首缺口正例上AUC约`0.806`，最终仍普通和连续均为零增益。

这两个反例共同证实：事实LRU窗口中的局部label质量，不能替代改选后resident集合、候选窗口、命中、
反馈和后续决策共同演化的反事实闭环。

## 5. 已完成且应继承的工程与算法收获

### 5.1 在线学习核心

- 真实eviction后由Ghost recall延迟追责；
- 低压力硬LRU保险，高压力才使用学习状态；
- fast memory跟随概念漂移，slow memory保留跨阶段经验；
- 公开名称固定为**Ghost引导的负熵正则乘法权重更新**；
- 历史FTRL命名不得夸大为已证明的完整FTRL-Proximal；
- 无反馈时保持中性，未召回不能反向奖励某个专家。

### 5.2 反馈与事务

- `true/false/unknown`首缺口分类；
- selected、actual applied、fallback、rollback、partial和unknown严格区分；
- 逐physical事件只stage，完整logical request/chain终结后才commit；
- selected Ghost与alternative shadow形成双侧相对loss；
- 同一expert同一chain只保留首个或最强有界证据，避免重复放大；
- 失败、不完整geometry、乱序、容量溢出和事务中止均fail closed或censor。

### 5.3 候选与复杂度边界

- 固定生产可见的64块LRU候选窗口；
- Ghost历史只能更新未来参数，不能把窗口外resident直接加入当前选择；
- 选择保持`O(window)`，状态、pending chain、Ghost和shadow都有硬上限；
- 不依赖物理block ID，不读取ref、payload、allocator、promotion或异步数据面内部状态；
- 不修改vLLM源码。

### 5.4 证据纪律

- `decision_cpu_ns`实际是`perf_counter_ns`选择区间墙钟elapsed，不是进程CPU时间；
- 普通hit、连续prefix、逻辑成本代理和原生goodput严格分层；
- phase/scenario只作事后切片，不能进入策略输入；
- 纯LRU不变时继承authority，不为候选commit变化重复运行；
- Fast失败立即停止，不追加seed、rate、容量或矩阵；
- diagnostic、一跳oracle和逻辑回放都不能冒充原生上下文扩展或吞吐。

## 6. 按影响排序的失败原因

### P0：整套proposal二选一的结构上限

v6以后即使责任、事务和漂移都已正确，策略仍主要生成LRU方案和一个手工方案，再由在线权重决定
整套采用哪一个。多个候选级信号不能互相补偿；只要新proposal与LRU共线或自身有系统偏差，学习器
就只能在两个不够好的答案中选择。

v8证明两方案可以完全不分歧；v9/v10证明广泛分歧也可能只制造churn；v11/v12证明更好的局部信号
仍可能在整套proposal中退化为与LRU等价的连续结果。

### P1：连续prefix主反馈极度稀疏

v12前的事实LRU审计统计出：

- 49,381次真实淘汰；
- 13,219个victim后来被召回；
- 只有104个召回成为请求第一个缺口；
- 其余13,115个只发生在首缺口之后。

因此普通recall数量严重高估了有效学习样本。104个正例还要再分到cold/learn/shift/adapt/recall和
六类scenario，无法支撑快速、稳定、跨情境的多维在线更新。未召回或scatter召回又不能安全当成
“淘汰正确”的负样本。

### P2：信号与LRU或合成位置结构共线

prefix frontier、position、past suffix、prefix频度、边际support和链锚recency都曾表现出局部
预测力，但canonical长请求会让候选位置、LRU年龄和未来连续后缀价值强相关。纯头部保护甚至可在
一跳label上接近定义性正确，却不代表跨请求复用能力。

静态token position不能进入下一策略；历史位置只能用于确认当前request结果顺序，不能直接作为
候选价值。

### P3：一跳标签缺少滚动resident反事实

一跳审计只回答“在事实LRU窗口中换掉哪个victim的未来label较好”，没有回答：

- 改选后哪些对象继续resident；
- 下一次候选窗口如何变化；
- 哪些hit/miss和Ghost反馈因此消失或出现；
- 在线权重在新轨迹上如何更新；
- 后续多个请求的连续prefix最终是增加还是减少。

v11和v12已经以闭环结果直接否定“高oracle tie/AUC即可授权实现”的推理方式。

### P4：普通命中与最高目标错位

v2、v5和v11都出现普通命中改善但连续prefix下降或不变。首缺口之后的scatter可能提高普通命中率，
却不能扩展可复用的连续上下文，通常也不能减少对应prefill工作。

后续指标顺序必须保持：原生有效上下文扩展倍数、goodput/吞吐 > 物理连续prefix > 普通命中 >
平均访问延迟。逻辑连续prefix只是进入原生验证前的筛选指标。

### P5：Python成本会吃掉小收益，但不是最终主因

v1和v7确有严重热路径成本；v8已经证明同类逻辑可以显著降本。v8以后多数版本的P95均在LRU
`1.05–1.49x`，低于当前`3x` guardrail，却仍未产生足够连续收益。因此下一阶段不应为了极小延迟
牺牲主目标，但也不能接受“零质量收益加额外成本”。

## 7. 本阶段暴露的数据、测试和分析缺陷

| 缺陷 | 风险 | 已形成的规则 |
|---|---|---|
| 普通命中把scatter与连续prefix混在一起 | 高估上下文扩展和prefill节省 | 主裁决只看连续prefix，普通hit只作诊断 |
| `decision_cpu_ns`命名误导 | 把墙钟elapsed误写成CPU时间 | 对外明确口径，当前净代理使用完整decision total-wall |
| 旧ARC读取窗口外T1/T2、full-resident扫描 | 与生产候选合同不一致并增加复杂度 | 固定64块窗口；窗口外历史只能更新常数参数 |
| 反馈在实际删除前提交或按physical事件重复提交 | 产生幽灵学习和重复credit | actual applied + terminal logical事务才可commit |
| 模糊贡献比例blame | 无法精确追责选中方案 | 只保留精确责任和双侧相对loss |
| block-event衰减时钟 | 长请求在一次复用机会出现前把信号清零 | 只用已完成request-chain generation推进学习时间 |
| 4-bit链锚年龄tier把18–20代压平 | 本应分歧的proposal退化为LRU | v12改为精确完成时钟；但路线No-Go后不再复活 |
| 一跳oracle与静态position结构混淆 | 把定义性排序误认为可泛化预测 | 下一路线必须先证明滚动闭环headroom |
| 104个首缺口正例被13,219个普通recall掩盖 | 高估在线反馈密度 | 分别报告首缺口、scatter、unknown和censor |
| 一次性审计脚本、label文字歧义 | 难复跑且可能误解公式 | 后续决定路线的审计必须版本化公式、命令、输入SHA和输出schema |
| 云端旧数据盘间歇性读取停滞 | 工件读取可能卡住，不能武断声称损坏 | 先闭合完整SHA，只运行必要读取；optional统计可为N/A |

更细的D75–D188逐项记录仍以v2、v3–v5和v6–v12原始审计为准，本文不复制全部命令流水。

## 8. 禁止复活的路线与做法

- 不做`ghost-pace.v13`，不再微调horizon、tier、权重、学习率、先验、Ghost/shadow容量；
- 不复跑v1–v12任一固定点，不增加seed、rate、8192或换容量抢救失败；
- 不恢复静态token position、旧prefix frontier或past suffix作为直接评分；
- 不恢复full-resident扫描、ARC隐藏窗口外状态或窗口外resident直接参与当前victim；
- 不把TinyLFU责任sketch、SIEVE变体或LHD代理冒充其标准算法；
- 不把未召回当正确淘汰，不用scatter/false质量补首缺口主目标；
- 不因局部target、AUC、oracle tie或单个phase收益提前进入heldout；
- 不修改SSD、payload、allocator、ref、promotion、异步数据面或vLLM源码来绕过策略失败；
- 不把逻辑回放、成本代理或diagnostic表述为原生有效上下文、吞吐或goodput。

## 9. 下一阶段改革方向

### 9.1 从整套专家轮转改为candidate-local联合排序

下一路线不再在“LRU方案”和“一个手工方案”之间二选一。结构入口是固定维度的候选级rank
aggregation/pairwise ranker：

- 低压力仍由LRU保险；
- 高压力对当前64块窗口中的每个候选计算`d<=8`个已完成、因果可见特征；
- 特征只来自时序、已观测连续prefix生存、scan/churn、压力和历史事务反馈；
- 在线学习直接调整候选级特征权重，而不是选择整套victim proposal；
- terminal first-break Ghost与retained-prefix-hit形成成对反馈，按请求链事务更新负熵正则乘法权重；
- 选择预算为`O(window*d)`单扫，状态、pending反馈和临时空间均有硬上限。

这仍保留第一次尝试最有特色的核心：面对不同工作集和概念漂移在线适应；低压力可以与LRU持平，
资源受限、replacement频繁时才积极利用学习状态。LRU只是保险和稳定tie-break，不再是策略主体。

### 9.2 实现前的只读入场门

结构候选尚未获得实现Go。必须先用冻结calibration工件完成版本化、只读、滚动resident审计，并
同时证明：

1. 因果组合信号相对冻结LRU产生至少`+0.25 pp`连续prefix headroom；
2. 收益不是由静态token position、request/tenant ID、phase/scenario、窗口外resident或未来label
   驱动；
3. shift/adapt/recall等高压力阶段不以其他低压力阶段的收益掩盖系统退化；
4. terminal first-break与retained-prefix-hit成对反馈数量、两侧类别和阶段覆盖足以支持在线更新；
5. 结论来自改选后完整滚动resident闭环，而不是事实LRU窗口的一跳AUC/oracle；
6. 审计命令、公式、输入SHA、Git身份、状态峰值和输出schema均可复核。

若仍只有104级别的稀疏首缺口、排序与LRU共线或仅有一跳优势，则该结构在实现前No-Go，继续寻找
更大幅度的策略结构改革，而不是转入参数调优。

### 9.3 Fast → Candidate → Release

只有入场门通过，才另立非`ghost-pace.v13`的新policy identity、合同和聚焦测试。正确性闭合后只
允许一次冻结calibration Fast，LRU继续继承authority。Fast必须同时严格提高连续prefix和冻结
成本下净节省；fallback 0、P95不超过LRU `3x`、窗口/复杂度/状态/因果合同保持为guardrail。

Fast双门通过后才能重复candidate一次；重复仍通过才可另行Go进入heldout。heldout通过后才允许
原生Linux A/B，其主要指标顺序为：有效上下文扩展倍数、goodput/吞吐、物理连续prefix命中；
TTFT/E2E和decision wall只作次级指标及`3x` guardrail。

## 10. 最终经验

第一次优化尝试最重要的经验不是“LRU不可战胜”，也不是“在线学习不适合缓存”，而是：

> 在线学习的适应性取决于动作空间、反馈密度和闭环可辨识性。把反馈做得再严谨，也不能弥补只有
> 两套共线proposal、首缺口样本极稀疏和一跳标签缺少滚动反事实的问题。

下一阶段应保留Ghost、事务反馈、负熵正则乘法更新和高压快速适应，但必须改变动作结构：让学习器
在64个候选内部组合信息并直接形成排序。只有这种结构先在无泄漏滚动闭环中表现出显著连续prefix
headroom，才值得承担后续实现和原生验证成本。

## 11. 证据入口

- [Ghost-PACE v1/v2实现与合同审计](2026-08-04-ghost-pace-implementation-and-contract-audit.md)
- [Ghost-PACE v2 Fast与v3 frontier修复](2026-08-05-ghost-pace-v2-fast-and-frontier-repair.md)
- [Ghost-PACE v3/v4/v5 Fast与链价值审计](2026-08-05-ghost-pace-v3-fast-and-chain-value-audit.md)
- [Ghost-PACE v6–v12改革、实现与最终裁决](2026-08-05-ghost-pace-v6-policy-reform-audit.md)
- [当前动态状态](../current-status.md)
