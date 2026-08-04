# Ghost-PACE v3/v4/v5 Fast No-Go与连续Prefix链价值审计

> 日期：2026-08-05。本文记录`ghost-pace.v3/v4/v5`在canonical calibration上的Fast、请求级
> 只读重建、WSL/云端环境边界和后续策略改革约束。逻辑回放与action cost不是原生GPU、
> 有效上下文、吞吐、goodput、物理命中或访问延迟结论。

## 1. 结论先行

`ghost-pace.v3`修复了v2在长上下文中从token 256后位置保护归零的问题，也把v2的两个决定性
错误victim减少为一个：紧凑差分元数据把`trace-00266`标为与LRU持平，但省略了相等请求的因果
行，因此只能确认结果相等，不能由该工件独立证明修复机制。但v3相对
同轮LRU仍只增加`3,440`个连续prefix tokens，即`+0.174967 pp`，低于预登记的`+0.25 pp`；
逻辑`net_prefix_saved`又低LRU `7.196160 s`。因此v3 Fast为**No-Go**，已经停止，不运行
Candidate repeat、heldout、原生策略A/B、goodput或容量搜索。

这次失败进一步缩小了根因：位置tier有用，但它只是静态位置先验。当前Ghost反馈仍按“单块后来
是否复用”学习，不能区分“该块是未来请求的第一个缺口”与“该块位于首缺口之后、只形成普通
散点命中”。v3的普通命中相对LRU增加`13,184` tokens，其中`9,744`（`73.9%`）没有转化为
连续prefix；当前在线目标与比赛主指标仍不对齐。

v4随后把Ghost recall分为首断点`true`、链后散点`false`和不可判定`unknown`。它在event
`51424`成功避免v3的唯一负例，并较v3增加480个连续tokens、降低`1.622 s` decision wall；但
full calibration相对LRU仍只有`+3,920 / +0.199382 pp`连续prefix，冻结成本净节省低
`5.544790 s`。普通增量中仍有70.0%是散点，且recall/multi-tenant分层倒退。因此v4同样Fast
**No-Go**；target修复不能替代全局双门。

v5随后把feedback延迟到匿名请求链finish，合并重复false，并按已观测压力episode分流fast/
slow。源码与聚焦正确性闭合，但唯一canonical相对LRU连续prefix为`-608 / -0.030924 pp`，外部
冻结成本净节省低`8.992175 s`；相对v4又少`4,528`个连续tokens。P95仅`1.186639x`、fallback
为0，因此这次失败同样来自策略目标质量，不是速度guardrail。v5已停止，详细裁决见第12节。

下一轮不得继续调位置tier、增加seed/rate/8192或恢复旧ARC路径。唯一值得改革的瓶颈是：
**把在线反馈从单块复用价值改成已观测的连续prefix链存活价值，同时保留压力分层、快慢记忆和
Ghost引导的负熵正则乘法权重更新。** 64块LRU集合只是有界物理候选窗口，不是最终排序规则；
高压力时仍允许在线学习在窗口内明显改写LRU顺序。

## 2. Material Passport与环境边界

- **Origin**：`experiment-agent/run + validate`；一个action-cost诊断点和一次canonical Fast，
  每个策略各执行一次，没有失败后追加实验点。
- **Code**：云端独立clean detached worktree
  `105d0a9e28b712614a72badf1519c7135934694f`；本地文档起点
  `127db4840e3cdf4184e93e563e6131cd230b6283`。
- **云端**：Ubuntu 22.04.5 Docker、kernel 5.15、Xeon Platinum 8352V宿主、128 logical
  CPUs/2 NUMA；容器`cpu.max=1200000 100000`即12 CPU配额、cpuset `0-127`、90 GiB RAM、
  swap 0、XFS数据盘。每个canonical策略命令显式`taskset -c 0`。
- **GPU与栈**：RTX 4090 24 GiB、driver 595.58.03、CUDA 13.0；项目Conda为Python
  3.12.13、torch 2.11.0+cu130、vLLM 0.23.0。
- **模型身份**：Qwen3-4B snapshot revision
  `1cfa9a7208912126459214e8b04321603b3df60c`；config SHA
  `8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a`，tokenizer-config
  SHA `d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101`。
- **数据**：canonical access SHA
  `422ace7f2188d8f088d3f26430aa3b6a710361afba48461208a3034be25a688b`；480 requests、
  `1,966,080` eligible prefix tokens、16 tokens/block、455 blocks、bounded mode。
- **工件根**：`/root/autodl-tmp/ghost-pace-fast-v3-105d0a9`；46项
  `MANIFEST.sha256`自身SHA为
  `e64eeb2d695665c346144d0cc71e703542ed9441829afe0649c3a889847d3bc7`，无`.tmp`残留。
- **Claim boundary**：WSL2只承担源码、静态检查与聚焦单测；本轮LRU、v3和成本画像均来自同一
  云端环境。云端本身是Docker而非裸机，绝对耗时不能与WSL或其他云机横比。逻辑回放只能说明
  固定trace上的策略行为，不能冒充最终有效上下文或吞吐结论。

原`canonical-preflight.json`在`taskset`内部采集亲和性，把命令的`[0]`误标为wrapper前环境。
原工件保持不改，另以SHA
`d478aac6ecf0830e779331533aad7bcce7431d7db8e870680253caf4993ac8cf`发布不可变更正：容器原始
cpuset为`0-127`、配额12核，canonical命令才是CPU 0。该字段错误不改变LRU/v3同机公平性。

## 3. Action cost固定点

同一模型的diagnostic共完成480/480请求，84个SSD→GPU blocks均prepared/completed，fallback和
解析错误为0。成本样本为：

| action | samples | P50 us/block | P95 us/block |
|---|---:|---:|---:|
| recompute | 5 | `1193.468` | `1369.065` |
| CPU load | 10 | `209.048` | `322.048` |
| SSD load | 2 | `2728.960` | `4504.343` |
| SSD store | 43 | `3202.129` | `3930.865` |

cost samples/profile SHA分别为
`fc17fef2e0520f12a44b155fbf604df3d20d0eac8434529729333ea5c64f9a15`和
`ebd65d417b9880a3205b53525993bc2940b2e7e8a69ea30d39b2b1929b17da6a`。30个numerical repeat
pairs中有3个不一致（`trace-00033/00241/00337`），且该检查不是same-boundary payload oracle，
所以只可作逻辑成本authority，不可提升正确性或原生claim等级。

## 4. Canonical Fast结果

| 策略 | 普通命中 tokens / rate | 连续prefix tokens / rate | select总和 / P95 | total wall总和 / P95 | 逻辑净节省 |
|---|---:|---:|---:|---:|---:|
| LRU | `1,168,704 / 59.443359%` | `1,168,704 / 59.443359%` | `0.536348 s / 13.605 us` | `55.131961 s / 1.295734 ms` | `+16.774036 s` |
| Ghost-PACE v3 | `1,181,888 / 60.113932%` | `1,172,144 / 59.618327%` | `6.304263 s / 161.586 us` | `62.539772 s / 1.495769 ms` | `+9.577876 s` |
| bounded Belady oracle | `1,191,584 / 60.607096%` | 未分析 | 未分析 | 未分析 | 未分析 |

v3相对LRU普通命中`+13,184`，连续prefix`+3,440 / +0.174967 pp`，逻辑净节省
`-7.196160 s`。v3 total-wall P95是LRU的`1.15438x`，满足允许`<=3x`的guardrail；失败不是
因为速度偏好，而是主指标最小收益和净节省同时未过门。

LRU与v3 decision trace SHA分别为
`b8574af3d009e8612ac0ae86f435b3ec21aa63129640b70819703d4d30a5326c`和
`5de4ed518377e1a397a703912ecf18c9dc29569ccd6f29eaa2fc85b72347ee04`；evaluation SHA分别为
`066be89db8a06a7e6f1ce0a2b284e53b5119f6f4e5e4696719c25cb6b6a32017`和
`eb4e84308bd212bf3bd08435208fd5cc0440540e527887b0d447568fef51aedf`。bounded Belady在流程停止
判决前被误先执行，trace SHA为
`e7c2fb6dc2a172daaa4e055f5720d1a0e500166f7d7a844465337b3f9b289660`；因候选已失败，没有运行
Belady analyze或三方compare。

## 5. 请求级只读重建

`request-diff.json`（SHA
`f24cfcd865171bd625a24599c2821fbf6a4bdb2eba08bf0ab21e8b5e6d07fe45`）以单遍流式方式从既有
access与两份decision trace重建resident状态，没有生成新decision，也没有使用未来标签或重新
计时。

- 480个请求中仅22个与LRU不同；连续prefix为12个更好、1个更差，普通命中为21个更好、1个
  更差。
- 分阶段与场景的普通/连续/散点增量如下；每行都满足普通增量=连续增量+散点增量：

| phase | ordinary Δ | continuous Δ | scatter Δ |
|---|---:|---:|---:|
| cold | +896 | +128 | +768 |
| learn | +5,328 | +1,504 | +3,824 |
| shift | +1,840 | +336 | +1,504 |
| adapt | +2,864 | +736 | +2,128 |
| recall | +2,256 | +736 | +1,520 |

| scenario | ordinary Δ | continuous Δ | scatter Δ |
|---|---:|---:|---:|
| agent | +624 | 0 | +624 |
| code-scan | +1,600 | 0 | +1,600 |
| cold-hot-migration | +3,792 | +1,792 | +2,000 |
| conversation | +864 | +384 | +480 |
| multi-tenant | +3,600 | +656 | +2,944 |
| RAG | +2,704 | +608 | +2,096 |
- `trace-00266`在元数据中恢复为与LRU相同；但紧凑工件省略全部相等请求的first-miss/victim/
  event行，只能证明结果相等，不能独立归因到位置tier。
- 唯一负例`trace-00202`仍损失`1,312`个连续tokens：v3在decision `19533`、event `51424`
  逐出token `1408`；该块已有8次访问、最近一次在event `51032`，位于64候选窗口最新端rank
  `63`，却仍以约`0.6667`的evictability被选中。
- 9个请求只增加首断点后的散点命中；普通增量中`9,744 / 13,184`没有转化为连续prefix。

因此，继续提高静态位置保护可能救下这一个块，却没有解决“在线反馈奖励散点复用”的结构性
错位，也容易把策略推回固定启发式。下一候选必须直接学习链存活价值，而不是再堆一个位置常数。

## 6. 数据、测试与操作缺陷登记

| ID | 发现 | 风险与处理 |
|---|---|---|
| D87 | 首次报告投影误以为`throughput.points`是列表，触发只读`KeyError` | 无数据/run影响；后续先列schema keys再投影 |
| D88 | 两次无界嵌套投影输出完整reuse/completion数组并被截断 | 输出不作证据；固定字段白名单与行数上限 |
| D89 | action报告的通用note仍写“需要native Linux”，但本run已是云端Ubuntu Docker | runner文案与环境事实不一致；仍因非same-boundary等原因保持diagnostic，不借错误文案升级claim |
| D90 | `raw.errors`在failed=0时保存480个空字符串 | 工件膨胀但不偏置指标；runner应只保存非空错误 |
| D91 | 第一次oracle validator漏传access参数，exit 2且未进入replay | invalid preflight，不计重跑或实验结果 |
| D92 | 第二次带参数但从`/root`启动，`ModuleNotFoundError`且未进入replay | invalid preflight；固定repo cwd后一次通过 |
| D93 | preflight在`taskset`内采集并误标亲和性 | 另发不可变更正工件；不覆盖原始证据，不影响配对公平性 |
| D94 | 流程在候选pair gate判决前先跑bounded Belady | 浪费`92.631 s`和约1.02 GB；候选先过自身门，且实现/输入不变的LRU/Belady改用冻结基线继承 |
| D95 | 收口检查未预检最小镜像是否提供`jq`/`rg`，三条只读命令失败 | 无工件/run影响；改用项目Python与`grep`完成同一检查，后续环境探测先于校验命令 |
| D96 | PACE replay只持久化selected rows的`candidate_scores`，validator又允许任意子集 | 无法证明token 1408为何严格胜过另外63项或是否发生tie；v4目标source slice须输出完整64项分解 |
| D97 | 生产diagnostic只有compiled tiers，没有每候选evictability、专家贡献、selected blame或完整score table | 生产/replay因果对账缺口；只在diagnostic增加有界明细，summary不承担该成本 |
| D98 | v3生产/replay parity fixture只有两个候选，不覆盖64项排序或`trace-00202`形状 | 不能由现有绿测推出真实错误decision已修复；canonical前增加目标slice parity |
| D99 | LRU/v3 evaluation均标记`semantic_stable=false`、logical/native candidate ineligible | 本轮未在性能双门失败后补source-first full-trace reproduction；可用于Fast停止，不能升级Candidate资格 |
| D100 | 紧凑request diff省略相等请求，`trace-00266`只有“equal and omitted”元数据 | 不能独立审计其first-miss、victim和事件链；公开表述降级为结果相等，不声称因果修复已闭合 |
| D101 | logical replay中`dependent_count`、`shared_prefix_degree`、`is_complete`均未观测 | 当前结果没有检验这些生产信号的预测力；不得把它们写成已验证的增益来源 |
| D102 | 紧凑工件只有`future_information_used=false`声明，没有完整候选及请求事件序列 | 源码审计未发现request/phase/scenario进入policy，但v4目标slice仍须显式证明三态只来自已完成访问 |
| D103 | 22个差异请求的因果行全部为`cpu_pressure=1.0` | 该固定点能诊断高压行为，不能证明跨压力bank适应性；低/高压力特色须到后续已授权分层证据才可声称 |
| D104 | 首次创建Coder同时指定`fork_context=true`与`agent_type=coder`，平台拒绝不兼容参数 | 没有Agent/文件/run产生；改为明确任务包且不fork完整历史后，平台创建固定Sol-high Coder，不发生模型降级 |
| D105 | Sol-high Coder首次时限checkpoint只有未完成补丁，尚未给出闭合验证 | 主Agent未接受该checkpoint或运行性能；续接同一Agent完成后再逐项复核 |
| D106 | 第一版生产tracker用content历史绑定位置判断recall，而不是当前请求的位置 | 聚焦测试暴露后改为当前request position；否则跨请求复用会错误分类Prefix-Break |
| D107 | 第一版selection-only native snapshot缺少v4新增tracker遥测字段 | selection-only恢复补安全默认值，完整恢复继续严格要求闭合字段；聚焦失败修复后只重跑原范围 |
| D108 | Coder先用base Python调用pytest，但该环境没有pytest | 没有测试收集，结果无效；最终验证只认项目环境的命令与输出 |
| D109 | Coder末版测试条件一度把v3 source-reconstruction拒绝从断言中移除，掩盖evaluation历史集合陈旧 | 主Agent恢复v1/v2/v3全部fail closed，并验证v4 diagnostic config可从source重建 |
| D110 | 第一版Prefix-Break tracker digest未绑定逻辑outcome key及下一generation/outcome sequence | 补入不可泄露request ID的单调身份与逻辑结果键，避免不同待消费状态产生同digest |
| D111 | 独立Luna tester所在base环境没有torch/pytest | 其runtime失败不作实现证据，只采纳静态审计；主Agent在项目环境重新验证 |
| D112 | 生产通用backing learner最初仍把v4 `unknown`当Ghost命中学习，并让`false`使用未缩放权重 | 改为unknown消费Ghost但零更新、false固定quarter scale；显式测试通用learner调用参数 |
| D113 | tracker构造器最初接受cap `4097`，违反4096 hard cap | 构造时拒绝bool、非正数和大于4096；补边界测试 |
| D114 | 第一版`diagnostic=true`会为目标event之前每个decision都生成完整候选表 | 增加显式`diagnostic_event_seq`，只允许预登记event扫描并要求该event真实产生完整decision |
| D115 | 既有三方compare把repository commit纳入逐字相等，并默认重放LRU/Belady | 对未修改LRU/公共语义的后续候选会造成纯浪费；合同改为只读carry-forward authority，旧工具拒绝时外部裁决，禁止伪造commit或为工具重跑 |
| D116 | 仓库外target driver第一次未显式设置`PYTHONPATH` | import阶段exit 1，未读取access或进入replay；无效stderr保留，补仓库绝对路径后再启动 |
| D117 | target driver第二版把`PRODUCTION_BOUNDED`常量名写反 | 仍在import阶段exit 1；旧driver SHA和stderr保留，修正后固定driver SHA再运行有效slice |
| D118 | v4 replay命令因PACE不消费cost而省略`--cost-profile`，但run manifest也因此未绑定成本SHA | decision有效；cost-aware analyze在验证后fail closed。没有为补元数据重跑策略，改用no-cost evaluation与冻结cost carry-forward公式外部裁决，资格保持false |
| D119 | cost-aware analyze失败后的检查命令没有先按exit gate，继续hash/read不存在的evaluation | 只产生两个只读错误，无工件改变；后续依赖命令必须先检查目标存在和前一步exit |
| D120 | 一次`rg`模式在双引号命令中包含Markdown反引号，shell误作命令替换 | 只产生`51424: command not found`，搜索其余部分仍只读；后续shell pattern用单引号或移除反引号 |
| D121 | Luna-max只读信号审计超过预期窗口 | 主Agent没有重复其任务；发出立即checkpoint后直接采信最终闭合结论并关闭Agent，未发生模型降级或文件/run改变 |
| D122 | v4工件未导出true/false/unknown、age/decay、overwrite/overflow/censor及实际update账本 | 无法量化信号稀疏和延迟，相关占比保持`N/A`；不得从总命中反推，也不为补账本重复v4固定点 |
| D123 | tester静态审计发现ambiguous miss虽返回unknown，后续链状态仍可能推进为false | 这是潜在污染路径，尚无本次Fast因果证据；后续ledger必须显式检查`unknown→false`，不能写成已证根因 |
| D124 | Sol-xhigh architect长时间未给出checkpoint或验证，却留下仅core primitive的部分补丁 | 委派证据判无效并关闭；主Agent逐文件接管、补齐adapter/测试/合同，不把该Agent声称为完成者 |
| D125 | v4 replay没有请求结束策略hook；第一版v5若只在recall更新便无法实现unknown整链回滚 | 增加opaque `finish_chain`边界；内置非PACE策略保持optional no-op，避免破坏既有replay |
| D126 | 第一版v5把`finish_chain`误插入`on_feedback`中部，静态编译因名字仅在运行时解析而未报错 | 主Agent代码审阅发现后立即重排；聚焦运行前已修复，未产生性能工件 |
| D127 | 无有效generation的unknown Ghost recall被严格校验抛异常，可能把缺失事务句柄升级为数据面失败 | unknown仍消费Ghost但不stage/更新；只有true/false缺generation才fail closed，聚焦测试覆盖 |
| D128 | production native snapshot/reproducer首版漏带v5 pressure episode和chain-credit摘要 | reference reproduction聚焦测试失败后补齐生产快照、重建adapter和手写fixture，原失败范围一次通过 |
| D129 | request-start rollback排空tracker abort队列时只处理当前generation，可能静默丢掉其他cap/order abort | 改为逐项转发所有opaque abort到engine；不触碰请求ID或数据面所有权 |
| D130 | PACE recall热路径仍采集立即更新前后weights，但v5只在finish更新，形成无效Python开销 | PACE路径移除两次快照，旧`saver`即时Ghost遥测保持不变 |
| D131 | v4 feedback-ledger schema把recall等同learner update，不能表示v5 finish-time聚合提交 | v4账本冻结为历史证据；v5 factory拒绝该开关，不能用旧schema伪装新算法诊断 |
| D132 | 本机首次聚焦命令误用base Python，环境没有pytest | 命令未收集测试、不算失败样本；定位既有`proj21-vllm`环境后只认其结果，未重复性能run |
| D133 | replay在invalid request finish后未排空tracker abort摘要，下一decision会与生产侧看到不同事务状态 | finish后排空opaque abort并对其他generation调用同一fail-closed hook；顺序replay不读取request ID |
| D134 | PCCL入口审计的两个25%信号门通过，但v5 canonical连续prefix反而低于LRU | 入口门只证明候选触及足量历史信号，不再当收益先验；v5按真实双门冻结，不追加run |
| D135 | 当前`expert_blame`是被选块的tier分解，不等价于“哪个专家独立主张驱逐该块” | v6先审计真实per-expert proposal责任；在责任合同闭合前不继续调feedback scale或宣称因果 |
| D136 | replay manifest只记录Python内argv，未记录外层`taskset -c 0`与`PYTHONHASHSEED=0` | 不重跑策略；补只读`command-evidence.json`绑定wrapper、exit、日志和明确未运行项，并重新闭合目录manifest |

独立Luna-max复算使用三份紧凑JSON，所有token/rate、phase/scenario和request闭包均通过；这些副本
本身不含commit、完整argv或环境，只通过SHA与云端全量工件关联，不能单独替代上述Material
Passport。`fast-stop-adjudication.json` SHA为
`0908598864f92a9daa5f0356f1407b4fe54320d44d7de5bc766a016c5a441cf8`，明确记录连续prefix最小
收益失败、净节省失败、停止已执行和所有未授权项。D87–D136均不是重复性能run，不与有效样本
合并。

## 7. 下一轮改革约束

下一轮仍须满足：

1. 64块LRU物理候选窗口，选择与临时空间`O(window)`；持久Ghost/摘要状态有硬上限，不能读取
   窗口外victim或扫描full resident。
2. 只使用决策时已经观测的请求位置、命中/首缺口、共享、复用和压力；后续真实访问只能通过
   事务feedback更新，禁止未来长度、phase/scenario和oracle标签。
3. 低压力时可保持LRU旁路；压力和复用竞争升高时，由在线权重明显重排窗口内候选，保留“资源
   越紧、压力越高，学习越有价值”的设计特点。
4. 准确公开名称仍是“Ghost引导的负熵正则乘法权重更新”；不得把历史FTRL命名夸大为完整
   FTRL-Proximal。
5. Fast主要指标仍为连续prefix；至少`+0.25 pp`且`net_prefix_saved`严格高LRU，total-wall
   P95允许到LRU的`3x`。任一失败立即停止；同时通过也只进入Candidate repeat，不自动解冻
   heldout或原生A/B。
6. 最终Release优先级是有效上下文扩展倍数、SLO goodput/吞吐、物理连续prefix命中，平均访问
   延迟再次；在Fast/heldout资格前不得用逻辑代理预写这些结论。

## 8. v4候选：Prefix-Break Ghost反馈

源码审计确认当前Ghost事务只保存`step`、`pressure`和三个专家的selected blame；后来命中Ghost
时，生产与replay都只按衰减后的单块recall更新。它们没有保存“该块是否成为当前请求第一个
缺口”，所以首缺口后的散点recall与真正截断连续prefix的recall获得同级学习权重。

v4只改这个反馈语义，不先更换评分公式或扩大候选集：

- 数据层按请求内已经完成的逻辑访问维护三态
  `prefix_break_recall = true | false | unknown`。`true`表示当前Ghost recall是此前连续链上的第一
  个已观测缺口；`false`表示链已被更早缺口打断；乱序、残缺、多group尚未闭合或tracker淘汰均为
  `unknown`。策略只接收三态，不接收request ID、phase/scenario或未来长度。
- `true`使用`1.0 × decay`更新selected blame，`false`只保留`0.25 × decay`的普通复用学习，
  `unknown`不更新。4:1是本候选预登记常数，不在calibration上扫参。
- 保留三个专家、17个pressure banks、快慢压力记忆、Ghost cap 512、低压LRU旁路和现有整数
  scoring。高压力下，重复发生的真实prefix break会更快改变专家权重；低压力仍贴近LRU。
- runner/coordinator拥有有界prefix-outcome tracker，最多4,096个active descriptors；每项只保存
  下一逻辑位置、链是否仍连续和结果是否闭合。超限淘汰只产生`unknown`，不得fail open为
  `false`。replay history仍上限65,536。
- policy/scoring/learner snapshot身份升级为`ghost-pace.v4`及scoring v5；compiled tier字节与公式
  不变时compiled-state可保持v2。任何新增反馈字段必须同时进入state digest、pending事务、
  validator和生产/replay parity。

### 修改文件与复杂度预算

| 范围 | 文件 | 预算 |
|---|---|---|
| 共享loss class/scale | `src/saver/scoring/pace_learner.py`、`src/saver/engine/pace_eviction.py` | recall feedback `O(1)`；selection不变 |
| 生产结果分类/遥测 | `src/integration/vllm/offloading/policy.py` | 每逻辑access摊销`O(1)`；tracker最多4,096项 |
| replay分类/adapter | `experiments/policy_replay/replay.py`、`experiments/policy_replay/policies.py`、`experiments/policy_replay/evaluation.py`、`experiments/policy_replay/__main__.py` | 每event摊销`O(1)`；不暴露request标签给policy；单event diagnostic显式寻址 |
| 工件合同 | `experiments/policy_replay/contracts.py`、`docs/policy-contract.md`、`docs/policy-replay-contract.md` | diagnostic完整覆盖64候选；summary保持紧凑 |
| 聚焦测试 | `tests/test_saver/test_core_learning_and_runner.py`、`tests/test_saver/test_core_executor_and_policy.py` | 只测反馈三态、事务、multi-group、parity和目标slice |

### 实现检查点与验证

v4已在`ab54dc468cde63a64f60c3559fea0e85495913a0`形成clean源码checkpoint。factory只构造
`ghost-pace.v4`，v1/v2/v3保持历史只读；scoring identity为
`pace.prefix-break-feedback-compiled-prefix-frontier-tier.v5`，compiled-state仍为v2。
descriptor与待消费outcome分别hard cap 4096，Ghost 512、history 65,536；selection仍只扫描
`max(64,4*n)`候选，普通summary不生成candidate table。

主Agent在项目环境的最终聚焦范围为12个直接测试，结果`12 passed in 9.16s`；目标文件
`compileall`、项目环境导入和`git diff --check`均exit 0。测试覆盖true/false/unknown、token 0、
乱序/残缺/multi-group、淘汰与旧generation、事务失败、通用backing learner scale、4096边界、
生产/replay parity、历史身份拒绝、selection-only snapshot和单event diagnostic。独立Luna的
runtime环境缺torch/pytest，故只把其静态发现D112/D113作为审计输入，不能把失败命令或无收集
输出计作验证。源码阶段没有运行benchmark、canonical、heldout、原生A/B或重型测试。

LRU实现没有变化。通用replay新增tracker只生成PACE可消费的反馈，位于LRU hit/miss、resident、
candidate及选择计时语义之外；evaluation的LRU命中/连续prefix公式也未改。因此本轮冻结继承
`105d0a9` LRU decision/evaluation及同输入bounded Belady、action cost，不重复运行。正式使用前
另写只读carry-forward authority，绑定新旧commit、所有输入/输出SHA和逐路径审计；若后续更改
LRU或公共可见语义，该继承立即失效。

### Fast→Candidate→Release

1. **Fast-source（已完成）**：纯函数固定三态：prefix-break Ghost recall为full loss、post-break为quarter loss、
   unknown不更新；pending→physical eviction→Ghost→recall事务闭合；multi-group只有全部逻辑结果
   已知才发标签；生产/replay digest与victim一致。
2. **最便宜证伪**：只回放canonical至event `51424`，在目标decision输出完整64项rank、三个tier、
   三项加权贡献、总整数tier、selected/blame和反馈class/scale。如果此前真实prefix-break反馈仍
   不能避免token 1408成为victim，立即停止，不跑完整canonical。该候选不能凭一次break反向改写
   更早decision；它必须从此前同类已观测反馈中学习，这是主要风险。
3. **Fast固定点**：通过目标slice后，只在相同云端/模型/CPU0运行一次v4完整canonical
   replay/analyze。纯LRU、bounded Belady和action cost用carry-forward authority继承，不重跑；
   若审计发现它们的实现、公共回放语义或固定输入有变化则继承失效并先停止。主要指标连续prefix
   至少`+0.25 pp`，逻辑净节省严格高LRU，total-wall P95 `<=3x`，fallback/identity/capacity/
   source semantics闭合。
4. **Candidate**：Fast全过后只重复相同固定点一次并跑受影响失败路径；两遍方向一致才可单独申请
   heldout Go。heldout上连续prefix和净节省仍须同时严格高LRU，不能调权重或阈值追数据。
5. **Release**：calibration与heldout均通过后才申请同云端、同Qwen snapshot和同资源的原生A/B；
   依优先级报告有效上下文扩展倍数、SLO goodput/吞吐、物理连续prefix命中，最后才是平均访问
   延迟，并执行实际修改面及Release门禁。

## 9. v4 target与Canonical Fast结果

### Target slice

clean `ab54dc468cde63a64f60c3559fea0e85495913a0`在同一云端项目环境、CPU 0、455块容量下，
先完成event `51424`的预登记slice。driver SHA为
`ab03e1a2411f1ad729d73a593ab890ab87d78ea6452234e9d5ca400012e11e1a`；完整access 122,880行只
用于合同校验，实际传给policy的是event `0..51424`共51,425行，未来71,455行传入数为0。
target工件SHA为`099b4d2b43f28c52da81a696d107ad3c59079a4697ae59fbca1ec838b1b87c96`。

v3错误victim `chain-sha256-v1:72a50d...c5090`仍在同一64候选窗口，但v4把它排到rank 41、
`selected=false`；实际选择`chain-sha256-v1:cbee81...129a6`。完整表逐项闭合rank、三个tier、
三个整数贡献、总tier、selected和blame。该门通过只能证明此前在线反馈改变了这一处决策，不能
证明整体收益；decision-level最近一次真实更新为`false`且scale `0.00378137`，它不等于当前
victim的未来反馈。target目录manifest自身SHA为
`4b961af5633d2046818031431a6e89fa02884c0a89a72ebf70a1f817235b7306`。

### 冻结LRU继承

只读carry-forward authority用AST逐节点比较LRU、resident/candidate、selection与evaluation
直接函数，并审计通用replay新增tracker的控制流：LRU `on_feedback`仍为no-op，新增tracker只向
PACE提供三态且位于未改变的选择计时边界之前。access、manifest、capacity、mode、model、
geometry、cost及旧LRU/Belady工件SHA全部绑定；authority SHA为
`d0934416d21fd92f0f82037e97f13f30c4d47fcf42095d73fe6a5fbdb6bf2299`。因此没有重复运行LRU、
bounded Belady或action cost，也没有把旧baseline commit伪装成v4 commit。

### Full calibration

target通过后只运行一次v4 full replay。decision trace SHA为
`71f52680d1a758113ef91ae5cc673df26916adebe6acaac211d6b0409756adb4`，run manifest SHA为
`809ea2d49d7d4e212e7c871e406d4569b9725636d446942a6fef2d21692062a0`，no-cost evaluation SHA为
`f704cc266b9d55b93cf3b34cc23e0615dd992127438859811471893471434bbd`。因D118，成本只由冻结
authority按既有公式外部代入，不能升级为工具原生qualified comparison。

| 策略 | 普通命中 tokens / rate | 连续prefix tokens / rate | select总和 / P95 | total wall总和 / P95 | 逻辑净节省 |
|---|---:|---:|---:|---:|---:|
| 冻结LRU | `1,168,704 / 59.443359%` | `1,168,704 / 59.443359%` | `0.536348 s / 13.605 us` | `55.131961 s / 1.295734 ms` | `+16.774036 s` |
| Ghost-PACE v4 | `1,181,776 / 60.108236%` | `1,172,624 / 59.642741%` | `6.405416 s / 151.375 us` | `60.917934 s / 1.334930 ms` | `+11.229247 s` |

v4相对LRU普通命中`+13,072`，连续prefix只`+3,920 / +0.199382 pp`，仍低于预登记
`+0.25 pp`；外部冻结成本下净节省低LRU `5.544790 s`。total-wall P95为LRU `1.030250x`且
fallback为0，速度guardrail通过，但不能抵消两个收益门失败。相对v3，v4连续prefix仅增加480、
普通命中减少112，total-wall总和减少`1.621838 s`、净节省改善`1.651371 s`：Prefix-Break反馈
方向有效，但幅度不足。

分层进一步显示credit仍错位：相对LRU的phase连续增量为cold `+128`、learn `+1,648`、shift
`+1,248`、adapt `+992`、recall `-96`；scenario为agent `+224`、code-scan `0`、
cold-hot-migration `+2,304`、conversation `+384`、multi-tenant `-656`、RAG `+1,664`。
普通增量中仍有`9,152 / 13,072 ≈ 70.0%`是首断点后的散点收益。

Fast裁决SHA为`c7085f9bcf42640638eae5bcca2a2cfdfc887e8a8ae9051a8974134e902272c6`，明确记录双收益门
失败与停止执行；full目录manifest自身SHA为
`a03a9c623d493938c991438189003676a3202efd38e99dade36e7e93331fb382`。没有Candidate repeat、
heldout、native A/B、goodput、容量搜索、额外seed/rate或矩阵。v4冻结为Fast No-Go。

## 10. v5前置信号审计

本节保留ledger-only Go之前的预注册审计状态；实际补采与裁决见第11节，不应再把这里的`N/A`或
“没有Go”当成当前状态。

Luna-max tester按“证据闭合后直接采信、不机械复核”的新规则完成一次只读审计。已证事实是：
v4仍以逐块Ghost为credit单位，`false`虽降为quarter scale，仍更新三个expert blame；普通增益中
70.0%仍是散点，且局部target通过没有变成全局双门通过。以下只属于推断：true反馈可能过少或
过晚；false仍可能污染prefix-frontier；recall/multi-tenant倒退可能来自跨场景干扰。现有工件
没有tri-state、age、overwrite/censor/update原始计数，所以这些占比全部为`N/A`，不能声称因果。

唯一保留的后续候选是 **PCCL-v5（Pressure-Conditioned Chain Credit Ledger）**：

- `true`只更新当前pressure episode的高压fast learner并进入slow learner；
- 每条已闭合请求链的`false`至多合并一次quarter update，只更新slow recency/reuse，不污染
  prefix-frontier fast credit；
- 任一`unknown`使该链隔离为unknown，不学习；延迟到旧episode的反馈只进入slow learner；
- episode最多保留当前/上一代，仍不向策略暴露request ID、phase/scenario、未来长度或oracle；
  64候选`O(window)`、Ghost/tracker/history硬上限和事务顺序不变。

它在当时不是实现，也没有Go。实现前必须有最小反馈账本：eviction/recall与三态计数、censor/
overflow/overwrite、age/decay/scale、eviction pressure bin、expert blame、实际learner update，及
分析侧按event关联首断点位置和“反馈是否早于下一次decision”。还必须检查`unknown→false`和
成功physical eviction/ready边界。字段缺失时只记`N/A`；ledger-only Go前不允许重复v4 replay补采。

PCCL的反馈路径预算`O(1)`、选择仍`O(window)`，修改面只允许policy/replay/直接合同/聚焦测试。
主要风险是真实true过少、压制false损失普通命中/net、episode冷启动和slow learner仍跨场景污染。
在取得独立ledger Go前不实施；未来若实施，任一future leakage、unknown降级、事务/digest/cap
失守、target回归，或Fast连续prefix `<+0.25 pp`、净节省不严格高LRU、fallback非零、P95超过
LRU `3x`，立即停止。

后续`/goal resume`已按用户约定构成ledger-only Go：只允许增加默认关闭、最多保留一条待drain
row的诊断接线及严格validator。runner必须在每次feedback后立即排空；工件行不含request ID、
phase/scenario或未来长度，分析标签只可在policy运行结束后按event_seq外部关联。云端只允许一次
direct ledger replay，不写新的大decision trace、不计性能样本，并要求decision semantic逐字等于
冻结v4 `e10b900de7053122541b5dc55630ad4ddbd415987751737451433a3978cfe020`。该Go不授权PCCL
算法、LRU/Belady/cost、heldout或原生A/B。

在读取ledger结果前固定PCCL-v5入口门槛：合同闭合与decision semantic相等为资格底线；此外，
同一request-chain/pressure episode内首个false之后的重复反馈必须占有效false更新质量至少25%，
且在原eviction所在episode结束前返回、并早于该episode至少一个后续eviction的true反馈必须占
有效true更新质量至少25%。有效更新质量定义为未censor且`learner_updated`行的绝对effective
scale之和，episode和request只可在policy结束后外部重建。25%表示候选至少作用于四分之一信号
质量而非稀有尾部；任一门槛失败即PCCL-v5 No-Go，不能用unknown或场景分布事后改判。

## 11. Feedback ledger与PCCL-v5入口裁决

### 11.1 实现与运行身份

默认关闭的ledger实现已形成并推送clean源码checkpoint
`beacdbb74044f4c1cdd1125de8b67c92f1fb5469`。配置必须在policy和`ReplayConfig`两侧同时打开；
policy最多暂存一行，replay逐次feedback立即drain。严格validator核对字段白名单、三态、age、
pressure bin、decay/class/final scale、censor、blame、learner update及eviction registry闭合。Sol-high
实现证据为目标`compileall`和import/schema通过、Ghost-PACE/replay聚焦`7 passed in 12.04s`、
最终ledger单测`1 passed in 8.97s`及`git diff --check`通过；按新工作流直接采信，没有机械重跑。

云端保留旧脏主树不动，从干净v4 worktree取`beacdbb`建立detached worktree。唯一一次direct
replay使用项目Python 3.12.13、CPU 0、原canonical access SHA
`422ace7f...a688b`、manifest SHA `330274b4...fba8`、1,073,479,680 bytes（455块）及
`logical_production_bounded`。它没有写decision trace、没有计时资格，也没有运行LRU、Belady、
cost/analyze、heldout、native、seed/rate或矩阵。122,880 events的decision semantic逐字等于冻结
v4 `e10b900de7053122541b5dc55630ad4ddbd415987751737451433a3978cfe020`。

工件目录为`/root/autodl-tmp/ghost-pace-feedback-ledger-beacdbb`。ledger、summary、analysis和run
manifest SHA依次为`3bbdd050...852a`、`0857df7a...c2b`、`f3f0795e...e4548`和
`a21d0095...779a`；driver SHA为`7311bf1f...6176`。加入链结束可行动性postprocess后，最终目录
`MANIFEST.sha256`自身SHA为`90178102906239a3ca9c029d91614649261b72d669fdc80f514f7731c6ea436b`，
逐文件`sha256sum -c`全部通过。

### 11.2 闭合事实

| 项目 | 结果 |
|---|---:|
| evictions | `48,564` |
| recalls / final registry | `932 / 512` |
| overflow / overwrite | `47,120 / 0` |
| true / false / unknown recalls | `13 / 919 / 0` |
| censored / learner updates | `496 / 436` |
| true有效行 / 质量 | `6 / 0.673931` |
| false有效行 / 质量 | `430 / 20.250941` |

闭合式为`48,564 = 932 + 47,120 + 0 + 512`，三态和为932，row数等于recall数，实际update数
等于436。true全体age P50/P95为`490/870` steps，有效true为`268/363`；false全体为
`454/985`，有效false为`268/390`。919个false中489个被censor，13个true中7个被censor。
unknown为0，所以本数据不能验证unknown隔离收益，也没有观察到`unknown→false`。

按有效质量加权，false blame为prefix-frontier `53.984%`、recency `40.021%`、reuse-density
`5.995%`；true则为`75.456% / 17.567% / 6.977%`。false质量约为true的`30.05x`，直接说明即使
false只有quarter scale，累计负信用仍压倒稀疏正信用；同时false主要打在prefix-frontier，支持
“false不再污染fast prefix-frontier”的靶向改革，而不是重写LRU窗口。

信号并不均匀：false质量中multi-tenant为`12.946191`，cold-hot-migration为`6.508617`，两者
合计约`96.07%`；true质量中multi-tenant为`0.611084`，约`90.67%`。adapt的2条true和RAG的2条
false有效质量均为0，conversation没有true。故本账本支持“高压力/资源竞争时学习更重要”，但
不能声称六类场景都已有充足正反馈，也不能从逻辑回放推出真实吞吐或上下文扩展倍数。

### 11.3 预注册门槛与额外事务检查

运行完成后才按`event_seq`关联request与外部episode键`(scenario, phase, pressure_epoch)`。原始
ledger行不含这些标签。有效false质量中，同一request/episode首个false之后的重复质量为
`19.936303 / 98.4463%`（416行），远高于预注册25%门；有效true的`0.673931 / 100%`均在原
eviction episode内返回且赶得上至少一个后续decision，也通过25%门。因此PCCL-v5获得**信号入口
Go**。

“任一unknown隔离整链”若要无未来泄漏，true/false不能在链结束前不可逆提交；实现必须先在
匿名generation事务中汇总，finish后才commit。为检查这一额外延迟，postprocess只读取上述
ledger、canonical access和冻结v4 decision trace `71f52680...adb4`，不重跑策略。6条有效true中
4条在request finish后仍赶得上同一外部episode的后续decision，有效质量
`0.408824 / 60.6626%`，仍高于25%。该postprocess脚本与输出均纳入最终目录manifest。

Luna-max首次独立复核直接采信：7文件manifest与上述算术闭合，但本地副本未携带大型access/
decision authority，不能在本地独立重算episode linkage；第一版postprocess还未自行检查输入顺序
和缺失episode。按该明确缺口修正后，最终脚本会fail closed检查access连续event、非空episode/
request、decision sequence/event顺序、ledger bounds/content linkage，并从冻结decision trace流式
重算semantic为上述`e10b...`。修正只重新生成派生transaction工件，没有重跑policy。大型authority
仍以全SHA和云端原路径绑定，不冒充已复制到本地的自包含工件。Luna-max最终只读复核直接采信：
7文件`sha256sum -c`和18项JSON/算术/脚本自洽检查全部通过，未发现新的fail-closed漏洞；外部
authority实际内容及4条actionable归属未在本地重读，继续明确列为未复制边界。

### 11.4 结论、限制与下一步

入口Go只证明两件事：重复false不是稀有尾部，且稀疏true在事务提交后仍有部分在线作用空间。
它不证明PCCL会提高连续prefix、净节省、吞吐或稳定性。尤其只有6条有效true，任何“100%及时”
都必须同时报告这个小样本；外部episode标签也不能进入实现。在线episode必须从已观测pressure/
bank状态构造，chain只能使用tracker已有的有界opaque generation，禁止传raw request ID、phase、
scenario或未来长度。

本轮Go到此用尽，不继续写PCCL源码。下一次用户Go后，Fast实现修改面限定为
`src/saver/scoring/pace_learner.py`、`src/saver/engine/pace_eviction.py`、
`src/integration/vllm/offloading/policy.py`、policy replay adapter、直接合同和聚焦测试：

- 每个active opaque generation只保留常数大小事务摘要；unknown使整笔事务丢弃；
- true在finish后更新其已观测高压episode的fast与slow；每链false至多一次quarter update，只进
  slow recency/reuse，prefix-frontier fast不吃false；迟到旧episode反馈只进slow；
- episode只保留当前/上一代，反馈摊销`O(1)`；victim选择仍在64块LRU窗口单扫`O(window)`；
- 先验证transaction commit/abort、unknown、tracker cap/eviction、digest、production/replay等价、
  phase/scenario不变性和固定靶向事件；再允许一次canonical Fast，LRU与cost均继承冻结authority；
- Fast必须同时达到连续prefix `>=+0.25 pp`和净节省严格高LRU；fallback为0、P95不超过LRU `3x`。
  任一失败立即No-Go，不追加seed/rate；双门通过前禁止heldout和原生A/B。

## 12. PCCL-v5实现与Canonical Fast裁决

### 12.1 源码与正确性身份

PCCL-v5最终源码checkpoint为`7286276dabfa806062caf128eecd4e6c25ee9f53`，已推送到
`origin/gzy`。producer/scoring/compiled-state身份为`ghost-pace.v5`、
`pace.transactional-chain-credit-compiled-prefix-frontier-tier.v6`、v2。实现使用opaque positive
chain generation；unknown/incomplete/rollback/cap/order异常整链abort；每链false合并一次且
总scale最多0.25，只更新slow recency/reuse；true始终更新slow，只有eviction和finish位于同一
已观测高压episode才更新fast。episode来自`effective_pressure > 0.20`切换，不读取外部标签。

本地项目环境两个直接模块为`69 passed in 11.40s`，另有目标编译与`git diff --check`；云端同
checkpoint clean detached worktree再次运行同两文件，`69 passed in 8.14s`。这次云端复核用于
环境等价，不替代策略收益。旧脏主树保持原样，未stash/reset/clean。

### 12.2 唯一Fast与冻结LRU

唯一有效run使用Ubuntu 22.04.5、项目Python 3.12.13、Xeon Platinum 8352V、cgroup 12 CPU
quota、`taskset -c 0`、Qwen3-4B revision `1cfa9a...f60c`、原122,880-event canonical access、
1,073,479,680 bytes/455块及`logical_production_bounded`。纯LRU、Belady和action cost均未重跑。
LRU从`105d0a9`继承，v5 carry-forward authority SHA为
`384bf89153f71eb67e308f86b9e0ac7601b60abd8ea460b91e73b85b9839a041`。

| 策略 | 普通命中tokens/rate | 连续prefix tokens/rate | select elapsed总和/P95 | total wall总和/P95 | 外部冻结成本净节省 |
|---|---:|---:|---:|---:|---:|
| 冻结LRU | `1,168,704 / 59.443359%` | `1,168,704 / 59.443359%` | `0.536348 s / 13.605 us` | `55.131961 s / 1.295734 ms` | `+16.774036 s` |
| Ghost-PACE v5 | `1,179,344 / 59.984538%` | `1,168,096 / 59.412435%` | `7.436505 s / 191.223 us` | `64.086728 s / 1.537568 ms` | `+7.781862 s` |

历史字段`decision_cpu`仍是`perf_counter_ns`测得的选择区间墙钟elapsed，不是进程CPU时间。v5
相对LRU普通命中`+10,640`，连续prefix却`-608 / -0.030924 pp`；外部冻结公式下净节省低
`8.992175 s`。total-wall P95为LRU `1.186639x`、fallback为0，速度guardrail通过，两个核心
收益门均失败。相对v4，v5普通命中少`2,432`、连续prefix少`4,528`，total-wall总和多
`3.168794 s`。

decision semantic、decision trace、run manifest和no-cost evaluation SHA依次为
`ff2727435d3e6ac03e3dc3024b977effecb0ea5cc8eb5250849e19baa28b26c6`、
`84e3877f157556bfd74b31618a4b125b3317cde14e06952bc3ac532784805eed`、
`2183a705ca8d6ef522378478cda5ac87b291b1834d583312bf0a4f0f898f47fb`和
`3d16748a468e9c4398e77fb9fe9a53065682ac38b5f27352c9fe0985b25ec574`。Fast-stop裁决SHA为
`7a05d0bb1efe184dfd916620c5eb1084270a9a6f54a8a862bef4a429afb8aabc`；补外层CPU/env命令证据后，
最终目录`MANIFEST.sha256`自身SHA为
`84c56bd6a34dd12efd2edd52e4144ea31170ec7583309e2489d4ace57648742e`。

### 12.3 退化集中位置

相对LRU的phase连续prefix增量为cold `+128`、learn `+992`、shift `-2,944`、adapt `+480`、
recall `+736`；scenario为agent `0`、code-scan `0`、cold-hot-migration `+1,536`、conversation
`+384`、multi-tenant `-2,624`、RAG `+96`。与此同时所有phase和scenario的普通命中增量均非负，
总增量`+10,640`。因此可直接下结论的是：v5把更多收益放在首断点后的散点，且shift/
multi-tenant抵消了其余连续prefix增益。

“false不进fast导致稀疏true无法及时重建权重”与“模糊tier blame责任错误”目前仍是源码和分层
结果支持的解释，不是已隔离因果。不能通过追加seed、rate或新的full replay把解释包装成证明。
v5按预登记规则冻结为Fast **No-Go**；没有Candidate repeat、heldout、native A/B、goodput、
容量搜索、额外seed/rate/8192或矩阵。

### 12.4 v6设计审计方向

> 本节是进入设计审计前的假设，已被
> [Ghost-PACE v6策略改革审计](2026-08-05-ghost-pace-v6-policy-reform-audit.md)取代。最终第一版为
> `recency/chain_value`两个真实proposal和disagreement-only精确Ghost；不采用三专家或责任
> sketch，v5已有fixed-share也不再写成新增机制。

下一方向保留Ghost与在线学习核心，但不再微调同一模糊blame比例：

1. 在同一64块安全窗口内，让recency、TinyLFU式复用、prefix-survival三个专家各自产生明确
   victim proposal；Ghost只记录成功eviction对应的专家责任bitmask，未来首断点recall只惩罚
   真正主张过该victim的专家。
2. 使用negative-entropy multiplicative weights加fixed-share/有界遗忘应对概念漂移；分享只由
   已观测pressure切换和已完成feedback触发，不读取phase/scenario或未来request长度。公开表述
   仍是“Ghost引导的负熵正则乘法权重更新”，不得夸大为完整FTRL-Proximal。
3. 分开连续prefix目标头与普通复用/吞吐头，避免链后false再次直接污染首断点权重。若要突破
   512项精确Ghost导致的大量overflow，只先审计固定大小、周期衰减、碰撞可量化的TinyLFU式责任
   sketch；不得改成窗口外无界逐对象victim状态。

设计预算仍是selection `O(window)`、feedback摊销`O(1)`、事务提交、硬状态上限、无full-resident
扫描和无未来泄漏。当前只授权合同、状态预算和最小反例设计；未形成新候选Go，不修改代码，也不
运行新的canonical、heldout或原生A/B。
