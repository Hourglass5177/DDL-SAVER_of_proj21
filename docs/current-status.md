# DDL-SAVER 当前状态

> 最后核对：2026-08-06。本文是唯一动态状态入口，只保存继续工作必需的事实。稳定架构见
> `docs/`，详细证据见`docs/analysis/`，历史执行过程由Git保存。

## 1. 当前路由

### 已完成且不重做

- vLLM公开Offloading接口上的唯一主数据面、SSD次层、promotion、MLT、策略适配和物理遥测
  已收敛；旧connector和第二套catalog/payload/storage已退休。
- Qwen3-4B单GPU三级恢复、persistence、shared-flight、partial-prefix、MLT off/auto/on、
  same-boundary正确性及online/LRU最小配对已有提交和工件。
- 策略回放Stage 0/1、`arc-lru-window.v2`实现及合同已经完成；核心严格`200 passed`、相关
  两文件`103 passed`和静态审计证据不因工作流调整重跑。
- 同一canonical calibration上的LRU、v2 bounded/full和bounded Belady各两遍回放已完成；
  可再生的大decision trace在摘要与SHA闭合后已经清理。
- Ghost-PACE v1实现、聚焦正确性、当前commit成本画像及首次canonical Fast已完成；其Fast
  `net_prefix_saved`失败，冻结为No-Go，不重复本次commit/trace/capacity/cost固定点。
- Ghost-PACE v2反馈编译降本、同云端source配对、一次action cost刷新及一次canonical Fast均已
  完成。v2普通命中虽比LRU多`13,072` tokens，连续prefix却少`992` tokens，逻辑净节省低
  `5.039932 s`，同样冻结为No-Go；不重复该commit/trace/capacity/cost固定点。
- Ghost-PACE v3长上下文frontier修复、聚焦验证、同云端action cost与一次canonical Fast均已
  完成。v3普通命中比同轮LRU多`13,184` tokens，连续prefix多`3,440 / +0.174967 pp`，但低于
  `+0.25 pp`门槛，逻辑净节省又低`7.196160 s`；冻结为No-Go，不重复该固定点。
- Ghost-PACE v4 Prefix-Break三态反馈、生产/replay接线、事务与digest、单event完整候选诊断及
  聚焦测试已形成源码checkpoint `ab54dc468cde63a64f60c3559fea0e85495913a0`。项目环境最终
  `12 passed in 9.16s`。event `51424`靶向门通过，但唯一full calibration中连续prefix相对冻结
  LRU仅`+3,920 / +0.199382 pp`，外部冻结成本净节省低LRU `5.544790 s`；双收益门失败，冻结为
  Fast No-Go。没有重复LRU/Belady/cost、Candidate repeat、heldout、原生A/B或重型测试。
- 默认关闭的v4 feedback ledger已在源码checkpoint
  `beacdbb74044f4c1cdd1125de8b67c92f1fb5469`闭合：policy最多一条待drain row，replay逐feedback
  排空，严格schema/汇总validator及默认关闭/语义相等/三态/censor/overwrite/overflow测试通过。
  Sol-high证据为目标`compileall`、import/schema、`7 passed in 12.04s`、最终ledger单测
  `1 passed in 8.97s`和`git diff --check`；主Agent按工作流直接采信，未机械重跑。
- PCCL-v5事务链credit已形成并推送clean checkpoint
  `7286276dabfa806062caf128eecd4e6c25ee9f53`。本地聚焦`69 passed in 11.40s`，同一云端项目环境
  复核`69 passed in 8.14s`；唯一canonical Fast相对冻结LRU普通命中`+10,640`，但连续prefix
  `-608 / -0.030924 pp`，外部冻结成本净节省低`8.992175 s`。P95仅`1.186639x`且fallback为0，
  说明淘汰原因是目标质量而非速度。v5冻结为Fast No-Go；没有重跑LRU/Belady/cost，也没有
  repeat、heldout、原生A/B、seed/rate/8192或矩阵。
- Ghost-PACE v6双真实proposal、精确责任Ghost、首断点一热loss与事务化pressure
  适应已形成并推送clean checkpoint
  `0b12bd6e2a14b6b2ee117f9a87fffa34206a11fa`。本地最终聚焦`70 passed in 12.30s`，
  两段式target通过；但唯一canonical Fast相对冻结LRU只增加`1,312 / +0.066732 pp`
  连续prefix tokens，外部冻结成本代理净节省仅`+1.854228 s`，低LRU `14.919809 s`。
  total-wall P95为LRU的`1.180624x`、fallback为0；速度guardrail通过，但双主门失败。
  全部连续增益只来自`multi_tenant`，cold/learn/recall及其余五类场景均为0。v6冻结为
  Fast No-Go；没有重跑LRU/Belady/cost、candidate repeat、heldout、原生A/B或矩阵。
- Ghost-PACE v7已闭合prefix-role utility、请求链事务、双中性bank、低压LRU旁路及生产/replay
  同义，最终聚焦测试为`26 passed`和`46 passed`。唯一云端source粗筛的core/production/
  logical replay mean分别为`189.166/353.650/99.614 us`；logical replay超过冻结绝对可行上界
  `39.564 us`约`2.52x`，因此冻结为source No-Go，未运行canonical Fast，也未重跑LRU。
- Ghost-PACE v8等价降本、聚焦验证、source拒绝门和唯一canonical Fast均已完成。source的
  core/production/logical replay mean为`18.615/43.359/31.647 us`，但canonical的49,381次选择
  与LRU逐次相同：连续prefix同为`1,168,704 / 59.443359375%`，净节省估算为`13.318850 s`，
  低LRU `3.455186 s`。P95仅为LRU的`1.047487x`、fallback为0，故失败来自质量而非速度。
  路由审计证明高压下两个proposal从未分歧；64个逻辑块event的utility衰减在长请求中早于
  eviction窗口生效，信号全部回到中性。v8冻结为Fast No-Go，不repeat、不重跑LRU。
- Ghost-PACE v9请求链时钟改革已实现：utility只在请求终结边界以`max(generation)`推进，stage与
  提前descriptor abort不推进，失败/无事务finish仍推进；scheduler event只保留边界校验和Ghost
  年龄。聚焦验证最终为`27 passed`与`46 passed`，长event-gap、63/64 generation、重复/乱序/
  失败finish及生产/replay同义均闭合。唯一云端source粗筛的core/production/replay mean为
  `18.438/43.927/33.436 us`，fallback 0，且三路径在event gap 4095、finished generation 1时仍
  产生`prefix_utility→recency`分歧；replay低于`39.564 us`硬门。唯一canonical Fast随即完成：
  普通命中`-512`、连续prefix `-2,624 / -0.133464 pp`，净节省代理低LRU `5.677971 s`；P95仅
  `1.053344x`且fallback 0。全部质量负差只来自`multi_tenant`，v9冻结为Fast No-Go，不repeat。
- Ghost-PACE v10联合改革已在`gzy@239261ae7aa9237920a041cf16850dabb36df3ac`之上完成实现、提交和
  唯一Fast性能点。候选将v9纯度proposal替换为事务提交、request-generation衰减的0–15连续
  prefix绝对频度，并加入最多512项、只作反馈的resident shadow；selected-exclusive真实删除发布
  Ghost，alternative-exclusive保留项发布shadow，二者只在selected/applied、fallback和完整逻辑
  geometry于terminal close严格闭合后原子发布。同链两专家等损失减去共同baseline后保持中性；
  scatter/unknown/rollback/partial/重插入均censor或abort。生产summary、diagnostic与replay已接到
  同一终态事务，逐physical事件只标`learner_staged`，真正logical commit由terminal telemetry计数。
  64块LRU窗口、常见`n=1`单扫、`O(window)`选择、低压硬LRU、fast/slow压力乘法权重及无未来信息
  边界保持不变；未修改SSD、payload、allocator、ref、promotion、异步数据面或vLLM源码。
- v10 Fast正确性已经闭合：最初31项PACE聚焦范围在旧合同迁移后均有逐项通过证据；另有两个非
  PACE命名的生产/回放边界、新增replay双侧事务和metrics终态计数，共35个唯一聚焦测试具备最终
  passing evidence。直接云端结果包括`2 passed in 8.57s`、新增双侧replay
  `1 passed in 7.59s`、metrics `1 passed in 7.87s`、历史v9 trace兼容
  `1 passed in 8.52s`和身份/错误术语`1 passed in 8.03s`；按提效规则没有把已通过31项机械重跑成
  一次批量。云端项目Python compileall通过，本地与云端显式git diff check通过。测试只在从
  `239261a`创建的隔离worktree运行，云端原有脏主仓库未改动；没有运行source benchmark、
  canonical replay、heldout、原生A/B、goodput、容量或矩阵，也没有重跑LRU/Belady/cost。
- v10已形成并推送clean checkpoint
  `92e8d179787b68d9c7f5e9ba60a488d928a7ebaf`，且唯一canonical Fast已经完成。相对冻结LRU，
  普通命中`-512`，连续prefix `-2,624 / -0.133464 pp`；冻结外部成本代理净节省仅
  `1.679260 s`，低LRU `15.094776 s`。decision total-wall P95为LRU的`1.237308x`且fallback 0，
  所以失败来自信号/目标质量而非速度。prefix-frequency实际选择8,837次并覆盖全部phase/场景，
  与LRU共有event中8,816次选择不同victim；v10相对v9也改变1,881次选择，但overall及全部
  phase/scenario普通与连续命中均逐字等于v9。v10据双主门冻结为Fast No-Go，不repeat、不进入
  heldout、原生A/B、goodput、容量或矩阵。
- v10后group-level只读因果特征审计已完成：没有调用policy或生成decision，只从冻结LRU轨迹重建
  49,381个64块窗口、3,160,384条candidate row，输出
  `/root/autodl-tmp/ghost-pace-v10-feature-audit-39a5446/prefix-feature-audit.json`，SHA
  `6f375ef0...29b1`。v10 absolute prefix frequency的一跳oracle tie为82.663%、mean regret
  1.201838；按已完成请求实际连续prefix计算的`prefix_support_total`为97.610%/0.013160，严格优于
  LRU 12,535窗、无更差窗。但纯position、past-suffix和旧chain-value在合成trace上与oracle 100%
  塌缩，属于结构混淆，禁止复活为静态frontier。稳定policy/replay合同此前仍写v9，已仅以文档
  修正为v10 identity、frequency和terminal bilateral loss（D174）；审计label文字歧义及trace混淆
  记为D175/D176，工件只作路线筛选，不作Candidate资格。
- Ghost-PACE v11 MPC已在clean `e6901b2915ae7217685cea02cee80406870ba71e`完成实现、合同和唯一
  canonical Fast。云端聚焦测试`32 passed, 45 deselected`，旧错误文本修复后的原失败命令
  `1 passed`；生产跨请求内容换位误用首次位置导致order abort的问题也已由当前请求位置修复并测试。
  唯一candidate连续prefix与LRU逐字相同（`1,168,704 / 59.443359375%`，`+0.000 pp`），仅在
  `multi_tenant/shift`增加112个普通scatter hit；MPC方案实际选择12,479次，证明不是未路由。
  fallback为0、total-wall P95为`1.131294x`，但冻结成本代理净节省约`9.879973 s`，低LRU
  `6.894063 s / 41.099609%`。双主门均失败，v11冻结为Fast No-Go；不repeat、不进heldout、
  原生A/B、goodput、容量或矩阵，LRU/Belady/cost均未重跑。
- v11后的v12只读信号审计已完成，没有调用policy或生成decision。冻结LRU的49,381次真实淘汰中，
  13,219个victim后来被召回，但只有104个召回形成请求首缺口，13,115个只影响首缺口后的scatter；
  exact-key访问次数、age和周期稳定度AUC仅`0.556/0.593/0.465–0.529`，已否决reuse-deadline微调。
  只使用先前clean-finish请求构建的链锚时钟则显示互补性：自身finish recency AUC `0.653`，向上游
  `4/8/16/32/64`块聚合分别为`0.806/0.799/0.787/0.764/0.716`；预先切片的16块版本在五阶段和
  六场景均高于LRU。该结果只有104个正例且限实际LRU victim，只授权v12 Fast设计，不是滚动命中、
  上下文扩展或吞吐证据。初版计数脚本把同一anchor按映射key重复累加的D180已用distinct
  anchor/request审计纠正；inverse-age结果不受该错误影响。
- Ghost-PACE v12事务化链锚时钟的实现与Fast正确性已闭合：当前identity为`ghost-pace.v12`，
  每content只保存精确完成代次和最多4个直接上游锚；常见单victim路径单扫，多victim/多group
  用固定8趟radix保持`O(window)`。第一版4-bit年龄tier把18–20代压平并由microtrace否决，已改为
  `[0,2^63-1]`精确时钟而非放宽测试。隔离云端worktree最终PACE聚焦为
  `32 passed, 45 deselected`，总回放合同为`1 passed`，`compileall`和`git diff --check`通过。
  测试迁移暴露的旧generation、`tiers`字段、旧victim断言、v11 role分歧依赖及隔离worktree
  owner传输问题已记为D183–D186。
- v12已形成并推送clean checkpoint
  `b9ed45b3e85df87fc10fc140acb9a01cbe999a58`，并经完整Git bundle SHA
  `ab3e57f5...a46996`传到云端，创建clean隔离worktree
  `/root/autodl-tmp/proj21-v12-fast-b9ed45b`。云端重启后旧工件一度出现元数据可见但内容/目录
  读取停滞；恢复后先闭合access、manifest和LRU authority三个完整SHA才运行，未重生成或替换
  authority。该暂态基础设施缺陷及错误进程探针记为D187/D188。
- v12唯一canonical Fast已经完成。相对冻结LRU，普通与连续prefix均逐字相同：
  `1,168,704 / 59.443359375%`，连续增益`0 / +0.000000 pp`。candidate select/total-wall总和为
  `6.562159/74.697260 s`，total-wall P95为`1.935526 ms / LRU 1.493768x`，fallback 0；在命中
  相同的冻结外部成本代理下，净节省为`-2.791262 s`，低LRU `19.565298 s`。双主门均失败，故
  v12及整条Ghost-PACE渐进微改革路线冻结为Fast No-Go；不repeat、不做v13、不进heldout、原生
  A/B、goodput、容量或矩阵，LRU/Belady/cost运行数均为0。
- `ghost-survival-ranker.v1`的Measurement Fast、analysis-only实现、authority-bound runner和固定
  Signal/Fast门已经闭合。继承成本被隔离为显式的`external_logical_proxy_not_native_performance`，
  candidate evaluation保持no-cost并绑定当前commit；全局evaluation/contract未放宽。Sol-high聚焦
  验证为`35 passed in 0.98s`，目标`compileall`和`git diff --check`通过；源码checkpoint已推送为
  `815b7dbffd69cb0817a24c4e32bc7880119adc97`。
- 云端D187已重新分类：XFS `/dev/md127`的实际字节复制和SHA正常，RAID1为`[UU]`，约24 GiB
  可用且内核无XFS/RAID错误；大JSON经SSH标准输出的卡顿不是坏盘证据，未运行`xfs_repair`、格式化
  或覆盖。冻结access/cost/LRU工件已完整预检通过，122,880 events、context 4096、block 16及全部
  SHA闭合。
- 第一次有效Signal尝试在candidate replay完成后因旧成本profile commit与candidate commit不同而
  退出2；该次保持workflow-analysis `N/A`。修复后按明确Go只重试一次：clean `815b7db`、CPU0、
  `PYTHONHASHSEED=0`运行444秒，exit 0、stderr空，全部工件SHA闭合。
- `ghost-survival-ranker.v1`唯一Signal/Fast为No-Go：连续prefix
  `1,168,720 / 59.444173%`，相对LRU仅`+16 / +0.000814 pp`，高压力增益0；dense feedback
  `245 < 1000`；decision P95为LRU的`2.167743x`虽通过3x guardrail，但逻辑净节省
  `-45.434451 s`。32,737次adaptive选择中约66.6%偏离LRU且无score tie，故失败是信号质量而非
  未路由。本ranker冻结，不做v2、repeat、heldout、原生A/B、goodput或容量矩阵。
- window-local bounded SIEVE结构控制已在clean `cef8888`、CPU0、`PYTHONHASHSEED=0`完成唯一
  calibration：连续prefix与普通命中都和冻结LRU逐字相同，六场景及高压力增益全为0；49,381次
  选择中49,215次仍选LRU头，仅166次分叉。P95为LRU的`1.060325x`，外部逻辑净节省
  `14.472231 s / 0.862776x LRU`。它在64块LRU窗口内已坍缩为近似LRU，故SIEVE visited/hand与
  queue分段组件冻结No-Go，不调参、不repeat、不接下一候选。
- SIEVE原始decision trace为`1,327,036,049 bytes`、SHA `ce74ab35...0d43`；在evaluation、外部成本、
  adjudication及窗口诊断闭合后已精确删除。保留的15 KB紧凑目录manifest SHA为
  `d9b07c74...789d`；分析后处理第二次整体物化JSON时RSS约4.8 GiB，记为工作流资源异常，后续改为
  单遍/流式汇总，不重复本run。
- `ghost-adaptive-prefix-admission.v1`的analysis-only合同、纯核心、单遍流式runner、固定门和聚焦
  测试已在clean `1d124e4bee0c30a2d5c5b3bb2ff1ef6d4d413c80`闭合并推送。云端项目环境的
  目标测试为`12 passed in 0.36s`，六文件`py_compile`、`git diff --check`和clean检查通过；未接
  生产adapter，也未修改全局replacement replay合同、SSD、payload、allocator、ref、promotion或
  异步数据面。
- 该准入候选的唯一canonical固定点已在CPU0、`PYTHONHASHSEED=0`单遍运行22.020877314秒，exit 0、
  stderr空，LRU运行数为0。连续prefix为`1,142,432 / 58.107096354%`，相对冻结LRU少`26,272 /`
  `-1.336263 pp`；高压力为`-0.775825 pp`，六场景只有`agent`不退化，最差`conversation`
  `-3.388672 pp`。虽然decision P95仅`264,007 ns / 0.203751x LRU`、外部逻辑净节省代理为
  `58.114258 s / 3.464536x LRU`，但收益主门和场景guardrail均失败，故正式Fast No-Go。
- 准入失败来自反事实责任信号不足而非成本：51,023次容量冲突中只有34次可归因Ghost反馈，
  47,483个Ghost在反馈前被容量淘汰；3,721次拒绝造成滚动resident退化，最终动作权重回到
  `admit=0.951033 / reject=0.048967`。按预登记停止条件，整个本轮queue/admission路线冻结，
  不做v2、repeat、seed/rate/capacity、heldout、原生A/B或goodput。紧凑Material Passport SHA为
  `43228d18...c320`，结果目录只有32 KB。
- `causal-prefix-leaf-signal.v1`已在clean `28e8c4ecf97802cd215b07ac1d4a561874ce5682`完成唯一
  analysis-only完整滚动固定点。冻结LRU被同一流式重建按overall/phase/scenario逐字复现，LRU运行数
  为0；49,367次容量决策中48,340次实际改逐LRU头的窗口内后代叶，证明动作高度活跃。候选连续prefix
  只增加`112 tokens / +0.005697 pp`，高压力只`+112 / +0.009494 pp`，收益全部来自
  `shift/multi_tenant`，其余phase和五类场景为0。整体`+0.50 pp`与高压`+1.00 pp`门均失败，故
  局部叶优先/cohort微改革路线正式Signal No-Go；不做v2、学习器补丁、repeat或后续性能点。结果
  JSON只有10,588 bytes，SHA `9f75db67...75f5`，stderr为空。
- 下一入口的请求链transition静态审计也已在实现前停止。生产clean-finish边界确实可发布匿名
  `previous cohort -> closed cohort`，但冻结trace的analysis-only乐观上界已不足：直接使用policy
  不可见的理想`prefix_group`标签时，简单recency准确率为`56.784969%`，在线一阶Markov top-1整体
  只有`43.423800%`、top-4只有`45.302714%`，覆盖`68.058455%`；反而scenario转移在有历史时准确
  `93.868922%`，说明明显受trace编排顺序影响。真实匿名content anchor只会比该上界更弱，故不实现
  transition scorer、不登记Fast、不运行replacement。

### 当前唯一任务

等待sql的旧路由已由用户明确结束。独立`policy-workload.v1`结构Fast已经完成：新增纯content
parent-chain IR、8点固定适应性套件、lookup-hash/canonical同源物化、manifest/quality合同和
summary-only CLI；adaptive trace v1–v3保持只读兼容，没有合并无共同祖先的`origin/sql@b7001a4`。
headroom升级为v2，在原LRU/ordinary bounded/full之外加入严格64物理窗口的prefix future control；
分析中发现“未来请求距离优先”会与ordinary Belady逐次等价，已纠正为无未来需求优先、再淘汰更深
未来prefix位置，并明确它只是贪心控制而非数学上界。跨模型固定点还暴露并修复了变长block bytes下
单victim可能释放不足的旧假设。

8点一次性本地Fast生成成功，只有`multi-tenant-abrupt-recall`具有calibration角色。其trace SHA为
`5f8ee3e95147550b1382820505a96497de6c38af1ff65daddcb951f150a085be`，48请求、16-token block、
容量455；LRU连续prefix为0。bounded prefix future control连续prefix为`33,600 tokens /`
`17.930328 pp`，ordinary命中增加`75,840 / 40.471311 pp`，6,517次replacement中6,512次偏离
LRU。LRU共有11,257次replacement、10,560次victim回访和44次首缺口，learn/shift/recall首缺口
分别14/14/16，全部预登记workload质量门通过。该结果只证明workload可辨识，不是策略或原生收益。

用户本次“Implement the plan”授权的唯一逻辑Signal已经完成，没有重跑LRU，也没有修改EWMA、
cohort、窗口、tie-break或状态上限。`ghost-chain-survival.v1`连续prefix为
`40,320 / 21.516393%`，相对LRU增加`40,320 / +21.516393 pp`；普通命中为
`92,800 / 49.521858%`。5,457次决策中5,453次偏离LRU，learn/shift/recall连续增益分别为
`+22.592213 / +19.364754 / +22.592213 pp`；4个cohort、1,152项content metadata和697项Ghost均
未触发容量淘汰，Ghost成功召回4,760次。选择墙钟P50/P95为`28,665 / 63,177 ns`，这里仍是
`perf_counter_ns`墙钟elapsed，不是CPU time或原生性能。Signal门通过且逐字复现前期一次性结构结果，
证明正式生成器保留了在线chain学习的可行动结构。

`ghost-chain-survival-net-fast.v1`已在clean
`45440d0d3a2f0077a313910fdd7b47bad14af996`、WSL2、CPU0、`PYTHONHASHSEED=0`完成唯一固定点，
LRU replay运行数为0。trace与冻结cost profile SHA分别为`5f8ee3e...85be`和`84ea511e...a83c`；后者
保留旧`abf2d7c`、context4096身份，只作为外部逻辑代理。候选连续prefix比LRU多`40,320 tokens /
+21.516393 pp`；毛增益代理`2.485091 s`，候选/LRU同步selector总墙钟为`0.191748 / 0.004857 s`，
扣除增量后逻辑净值仍增加`2.298200 s`。候选完整decision P95为`1.065060 ms`，同窗口LRU可比
control为`1.003416 ms`，比值`1.061434x`。全部双主门、clean/fallback/quality和3x guardrail通过；
Signal/net结果SHA为`4d7ef0b0...18f80`和`1ae9a699...bf295`。这仍不是原生有效上下文或吞吐结论。

用户要求直接推进下一步，现登记一次`ghost-chain-survival-adaptability-suite.v1`书面Go。固定测量点是
冻结8点suite中除calibration外的其余7点整体，候选配置不变；每点先从同次quality/headroom结果
carry-forward LRU，只运行候选一次，不跑成本、repeat、heldout或原生。唯一主要指标为7点汇总连续
prefix token增量；baseline为7点LRU汇总。guardrail为低压稳定点不低于LRU `-0.25 pp`、任何单点不
低于`-1.00 pp`、至少5/7点非负、所有bounded prefix-control存在正headroom的点候选不得为负、
fallback为0且有界状态不溢出。汇总主指标非正或任一guardrail失败即停止并只做一次结果归因；通过
也只形成Candidate方向，不直接解锁heldout、原生A/B、goodput或容量搜索。

上述适应性套件已经一次性完成并按guardrail **No-Go**。7点合计连续prefix从LRU `609,984`增至
`737,344`，增加`127,360 tokens / +9.297328 pp`，6/7点非负：低压稳定`0 pp`、高压稳定
`+18.161596 pp`、渐变`+15.061475 pp`、RAG `+15.542763 pp`、Agent分支`+1.293103 pp`、
模型切换`+1.682692 pp`。唯一增长对话为`-2,512 / -2.303404 pp`，超过单点`-1 pp`停止线；
其future control headroom为0，但424次决策中421次偏离LRU且只有3次Ghost召回，损失集中在shift
`-5.164474 pp`。这说明下一结构缺口是“有效Ghost证据不足时退回LRU”，不是热度常数或速度。

模型切换点首次运行在策略前因混合block bytes被旧单geometry helper拒绝，保持N/A；修复只给
analysis-only chain runner显式mixed-bytes路径，production replay默认合同未放宽。随后聚焦
`23 passed`，只重跑该失败点一次，fallback为0；其余6点和LRU均未重跑。RAG的57次Ghost capacity
eviction是有界表正常替换，最终count未超过capacity，不误判为溢出。suite summary SHA为
`8f410ed6...cd794`；完整证据见
[Fast与适应性套件审计](analysis/2026-08-06-ghost-chain-survival-fast-and-adaptability.md)。

用户现已书面Go全面修复并要求修复后对8个新workload依次重测一次LRU。当前唯一候选为
`ghost-chain-survival-evidence-gated-takeover.v1`：v1 chain heat、cohort EWMA、64物理块窗口和
有界Ghost保持不变；新增只消费成功且事务提交的历史反馈，以已完成Ghost recall physical blocks /
evicted physical blocks的快慢EWMA衡量接管证据，阈值固定为“每64块窗口至少一次recall”。证据不足
硬LRU，形成后才允许chain heat接管；abort不发布证据，不读取phase/scenario/tenant或未来信息。

修复代码与聚焦测试形成clean checkpoint后，固定顺序为：低压稳定、高压稳定、突变校准、渐变、
RAG、增长对话、Agent分支、模型切换。每点先独立重跑一次LRU/headroom并保存当前commit、环境、argv、
trace/manifest/quality；这是用户对本轮基线重测的明确授权，完成后不再重复。8点LRU全部闭合且与同一
确定输入一致后，才以相同顺序各运行候选一次。唯一主要指标为8点汇总连续prefix token增量。

Fast继续线为：增长对话及任一单点不低于LRU `-0.25 pp`；校准、高压稳定、渐变和RAG至少保留v1
连续prefix token增益的80%（分别至少`32,256 / 32,397 / 45,159 / 21,773` tokens）；两个Agent点
保持正增益；8点汇总严格为正；fallback为0、状态有界。校准成本代理净值还须严格高于LRU，完整
decision P95不得超过同窗口LRU control `3x`。任一门失败只做一次结果归因并停止该候选，不扫参数、
seed/rate/capacity，不运行heldout、原生A/B、goodput或容量搜索。

本轮现已完成并判定 **Candidate Go**。在clean `c1238231`、WSL2、CPU0、`PYTHONHASHSEED=0`上，
8点按固定顺序各重跑一次LRU/headroom，再用完全相同输入各运行候选一次；无自动重试。7个旧适应性
点的trace SHA、LRU完整状态与指标逐字段复现，calibration也复现LRU连续prefix为0。8点LRU合计为
`609,984 / 1,557,248 = 39.170639%`，候选为`771,744 / 49.558195%`，增加
`161,760 tokens / +10.387555 pp`。

唯一旧负点增长对话由`-2,512 / -2.303404 pp`修复为与LRU逐字一致：421次decision全部因Ghost
证据不足硬退回LRU；高压稳定、calibration、渐变和RAG仍分别保留v1增益的
`97.08% / 95.00% / 96.43% / 92.59%`，两个Agent点均为正。fallback总数为0，状态表均有界。
calibration冻结外部成本代理相对LRU逻辑净增`2.119182 s`，candidate/comparable-LRU完整decision
P95为`1.076046x`，全部预登记门通过。该结果仍是synthetic identity逻辑回放与外部成本代理，不是
原生上下文、吞吐、goodput或延迟证据。完整报告见
[Ghost证据门控接管Candidate Fast](analysis/2026-08-06-ghost-chain-survival-evidence-gated-takeover.md)。

### 已完成的workload前置审计

生存排序、window-local SIEVE、single-victim incoming admission、局部后代叶、已闭合链transition和
`cache-class-signal-audit.v1`均已触发停止条件。hint审计确认现有vLLM公开`kv_transfer_params`确实可在
external-prefix lookup前携带应用类别，无需改vLLM；但修正分析器窗口后，乐观使用analysis-only
`scenario`的current+online-next-class规则在49,381次容量决策中**一次也没有偏离LRU头**，普通与连续
prefix均严格`+0 tokens / +0 pp`。因此不实现cache-class合同，不做类别/字段/转移调参。

多层只读审计也已在实现前停止。正常policy pair中LRU与在线策略共享deferred/adaptive backing、SSD
容量和promotion数据面；既有480请求原生配对的demote/promote、physical external-hit和SSD→GPU
completed完全相同。后续3 RPS工件虽证明SSD恢复可帮助SLO goodput，但306个backing块中277个已有
reuse，只有29个未reuse且安全删除的写入上界约9.5%；没有SSD容量竞争或“另一个块因错误选择未被
保留”的证据。新backing learner至多先改变写放大，不能据此预测上下文或命中增加，故不实现。

`oracle-action-surface-audit.v1`已经闭合并停止扩窗方向。临时分析器逐项复现冻结bounded Belady的
overall、五phase、六scenario和47,951次决策；full-resident Belady随后查看全部455个resident。相对
冻结LRU，bounded oracle连续prefix为`+21,744 tokens / +1.105957 pp`，full oracle也只有
`+54,832 / +2.788900 pp`；LRU的797,376个miss tokens仅理论减少6.88%。full仍使用不可部署的未来
信息，且其continuous只是普通Belady的观测值，不是专门连续prefix最优解。即使拿到完美未来并违反
64窗口，当前trace也没有用户要求的较大收益空间，故不申请扩窗或全局queue、不实现oracle近似器。

上述临时分析已收敛为`experiments.policy_replay headroom-audit`，作为sql→policy的独立紧凑接口。
它不生成decision trace或新SHA，一次同时给出LRU/bounded/full、实际miss/replacement/occupancy压力、
64窗口分叉和victim首缺口反馈密度。云端冻结access单次约25秒，逐字段复现旧LRU/bounded的overall、
phase和scenario，并复现full结果。LRU的49,381次replacement都发生在occupancy pressure 1.0，access
miss率40.56%；但13,219次victim回访只有104次是首个prefix缺口，13,115次为scatter。容量高压成立，
可学习的连续prefix反馈仍极稀疏。

`origin/sql@b7001a4`现有五个LMCache lookup-hash场景已完成首次接口审计。该分支没有提交生成后的
trace/manifest；场景也尚未同时覆盖多租户竞争、A→B→A热点迁移和突发漂移。`zipf_stress`把随机
hot block串进chain hash，不同前驱下同一content不会得到同一hash，故其hot-block复用叙述当前无效。
不得直接合并该分支的大范围删除；策略侧新增`headroom-audit-lmcache`薄适配，只作合成hash逻辑分析，
不放宽正式access/native合同。

唯一sql默认RAG固定点已完成：16请求、每请求516 blocks、576 unique blocks、容量455。LRU普通与
连续prefix均为0；bounded Belady 64普通命中`47.7955%`，连续prefix仅`3.125% / 4,128 tokens`；
full-resident Belady连续prefix为`82.4855% / 108,960 tokens`。LRU 7,801次replacement全部发生在
occupancy pressure 1.0，但只有15次首缺口反馈。该点证明新workload可产生巨大全局空间，却仍把多数
收益放在64窗口外且缺少在线自适应样本，故只作管线/机制证据，不授权策略Fast。

sql侧正式workload仍未授权策略性能结论；正式trace仍须加入多租户冷热竞争、A→B→A突变和recall，
并证明64窗口内有明显连续prefix headroom及更密集的因果反馈。下述一次性合成点只授权结构Signal，
不替代sql正式工件或原生资格。

一次性`chain-causal-action-probe.v1`现已书面Go，仅用于新漂移负载的最便宜证伪。固定输入为
48请求、每请求244 blocks、两租户交替、`A/B→C/D→A/B`三段、每段活动prefix工作集480 blocks、
容量455；LRU与bounded/full headroom在同一次summary中计算。探针只用policy已可见且稳定的
`token_start`，在严格64块LRU窗口中优先淘汰更深prefix块、相同位置保持LRU，不读取phase/tenant、
request ID、未来或窗口外resident。唯一主指标为连续prefix相对LRU；达到`+5 pp`才允许设计chain级
Ghost在线候选，否则立即停止该结构方向。该探针不是候选策略，不授权heldout/native/goodput。

`chain-causal-action-probe.v1`唯一固定点已通过：LRU连续prefix为0；max-depth因果控制达到
`24,192 tokens / 12.909836%`（该探针共8,009次replacement且全部偏离LRU头）；learn/shift/
recall分别为`22.592213% / 7.530738% / 8.606557%`。它只证明稳定位置在新负载的64窗口内可行动，
不是要复活旧position参数策略；不重复该探针。

下一唯一Signal登记为`ghost-chain-survival.v1`：每个请求以已到达的首个content作为匿名chain cohort，
只在请求完成后提交content→cohort/position；本次完成访问中的真实hit与Ghost recall（包括scatter）只
用于估计该chain未来再次出现的因果需求，不记作当前连续prefix收益。cohort维护按请求代际惰性衰减的
fast/slow EWMA（`alpha=1/2`与`1/8`，组合`fast + slow/4`）；严格64窗口先淘汰最低chain heat，
相同heat淘汰最深已观测position，再以LRU tie-break。未知/未完成chain为0，低pressure最终实现必须
硬LRU。固定输入、容量和主指标不变；整体连续prefix至少`+5 pp`且learn/shift/recall均为正才允许形成
正式策略候选，否则整条chain-survival路线停止。Signal不提供成本或原生资格，不授权heldout/native。

上述登记Signal已按唯一固定公式完成一次内存证伪并通过，不再重跑或调参：LRU连续prefix为0；
`ghost-chain-survival.v1`达到`40,320 tokens / 21.516393%`，普通命中为
`92,800 tokens / 49.521858%`，共5,457次replacement、5,453次偏离LRU。learn/shift/recall
连续prefix分别为`22.592213% / 19.364754% / 22.592213%`，三段均为正；相同输入的静态
max-depth控制只有`12.909836%`，在线chain heat在shift和recall上提供了额外收益。该结果只解锁
同算法的独立事务化policy与summary-only runner实现，仍不解锁heldout/native/goodput；正式实现
必须在同一固定点复现收益并报告`perf_counter_ns`选择墙钟开销，不能把Signal写成原生或净节省结论。

独立正式实现和唯一固定点现已完成并通过，不再重跑该Signal：聚焦合同测试`8 passed`；正式runner
只运行候选并carry-forward LRU（`lru_replay_run_count=0`），逐项复现`40,320 / 21.516393%`连续
prefix、`92,800 / 49.521858%`普通命中及三段`22.592213% / 19.364754% / 22.592213%`。
5,457次replacement中5,453次非LRU、fallback为0；4个cohort、1,152项metadata、697项Ghost均未
溢出。选择`perf_counter_ns`墙钟elapsed总计`173,325,756 ns`，P50/P95为`26,454 / 54,288 ns`。
该结果只完成Signal质量门；runner尚未测完整decision total-wall，也未应用外部成本代理。

指标优先级不变：原生有效上下文扩展倍数 > 原生request goodput/token throughput > 真实GPU-ready
连续prefix命中 > 平均/P95延迟和资源。当前准入Fast仅是逻辑代理No-Go，既没有也不得声称原生收益。

### 暂停前旧路由（已覆盖）

用户现已暂停目标。本阶段在正式Signal通过和独立policy/runner落地处收口，不继续实现或运行成本Fast、
低压guardrail、heldout、原生A/B或goodput。`ghost-chain-survival-net-fast.v1`只保留为待恢复设计：
算法、容量、EWMA和64窗口不调；完整decision wall只作guardrail，相对净增益扣除同窗口candidate/LRU
selector墙钟差并使用冻结recompute/CPU-load P50。它当前**没有Go且未运行**。

当前唯一下一步是等待sql侧交付正式、可复现且与策略接口解耦的多租户高压trace，至少包含冷热竞争、
`A→B→A`突变/recall和重复长prefix。新正式trace先只跑一次LRU/bounded/full headroom及反馈密度；
有明显64窗口空间后，才在新输入上复核`ghost-chain-survival.v1`，再另行书面Go成本Fast。当前合成
48-request Signal不重跑、不冒充正式workload或原生收益；用户恢复目标前保持等待。

### 本阶段停止条件

- 不复活或重跑`ghost-survival-ranker.v1`，不调整其特征、权重、warmup、Ghost、state cap或pressure；
- SIEVE结构控制已失败，不实现SIEVE式visited/hand、probation/protected queue或分段replacement补丁；
- 新准入候选已经未通过整体/高压连续prefix门和六场景guardrail，整个queue/admission路线已经停止；
  不做v2，不扫seed/rate/capacity；
- admission若需要扫描64窗口外resident、读取未来请求、把scatter当奖励，或绕过现有公开
  `prepare_store`过滤边界，立即停止；
- `causal-prefix-leaf-signal.v1`只运行唯一冻结固定点；若任一预登记收益/覆盖门失败、合格结构动作
  少于1000、需要当前请求边或窗口外resident才能产生收益，立即冻结整条局部叶优先/cohort路线，
  不做v2、权重/深度/窗口调参、repeat、seed/rate/capacity；
- 即使信号门通过，也只解锁独立analysis-only Candidate设计；在候选同时严格提高连续prefix与净节省
  前，不运行heldout、原生A/B、goodput或容量搜索；
- 已闭合链transition的乐观标签仍弱于recency且受trace顺序影响，不实现Markov/transition v1，不用
  更高阶、top-k、平滑、窗口或metadata调参绕过；
- `cache-class-signal-audit.v1`只跑上述一个combined current/online-next-class规则；若未过整体、高压或
  场景门，停止可选hint接线，不改字段组合、类别粒度、转移阶数、平滑、窗口、seed、rate或capacity；
- analysis中的`scenario`只是乐观代理，禁止写入`PolicySignals`、PACE candidate metadata或生产
  `kv_transfer_params`；真实hint必须由调用方独立提供，且其测试生成由sql侧合同拥有；
- 修正后的hint固定点`max_window=64`、`non_lru_count=0`，故cache-class/workflow-hint路线已停止；不
  实现合同、不试更细类别、prompt派生类别、next-step、字段组合或容量分区；
- multi-tier审计若发现公平LRU已使用同等全量SSD backing，或收益必须修改SSD/promotion/allocator/
  workload schema才能产生，则本轮立即No-Go，不用选择性阈值或队列参数制造伪差异；
- multi-tier审计已由相同物理结果和缺少SSD有价值竞争证据触发No-Go；不新增backing learner、准入
  阈值、watermark、队列预算或原生固定点；
- full-resident Belady只作不可部署的理论上界；必须先逐项复现冻结bounded Belady overall/phase/
  scenario，失败则结果无效；不产出策略decision、不运行heldout/native/goodput；
- full oracle已仅比LRU高`2.788900 pp`连续prefix、减少6.88% LRU miss tokens，扩窗/全局queue路线
  停止；不实现Belady近似、扩大窗口或重跑容量来绕过；
- 新workload先用`headroom-audit`做一次summary-only筛选；只有容量/命中压力、oracle空间和首缺口
  反馈密度同时成立才进入策略Fast，否则立即换负载；不因同一输入重复跑LRU或oracle；
- sql默认RAG的full headroom虽大，但bounded连续prefix仅`+3.125 pp`且只有15个首缺口反馈；不通过
  增加query、换容量、扫参数或复活position保护直接绕过，须先补多租户A→B→A漂移负载；
- `chain-causal-action-probe.v1`只运行上述一个固定漂移点和一个max-depth规则；低于`+5 pp`立即停止，
  不改深度公式、阈值、窗口、容量、请求数或phase编排；
- `ghost-chain-survival.v1`只运行登记的fast/slow EWMA与固定组合；若整体不足`+5 pp`或任一phase不正，
  不调alpha、slow权重、cohort key、深度公式、请求数、容量或phase布局；
- 不提前运行heldout、原生A/B、goodput、容量搜索或完整矩阵，也不把逻辑代理写成原生收益。

### 已冻结实现与环境证据

第一个候选`ghost-pace.v1`已经在干净`abf2d7c57fc92e535613905203f8ef2f59fa5f11`
完成当前commit成本刷新和一次canonical calibration Fast。source-first compare语义稳定、fallback
为0、容量/模式/成本身份一致；连续prefix比LRU多`4,944` tokens、`+0.251465 pp`，只比
`+0.25 pp`门槛高`0.001465 pp`，decision total-wall P95为LRU的约`2.041x`，但逻辑净节省
低LRU `48.378986 s`，因此Fast **No-Go**。不得重复本固定点、进入Candidate repeat、heldout或
原生A/B。详细实现、工件SHA、分段结果和缺陷见
[Ghost-PACE实现与Fast审计](analysis/2026-08-04-ghost-pace-implementation-and-contract-audit.md)。

当前`053cfd1f70a48295546a4e21639045018708f230`已形成`ghost-pace.v2`源码checkpoint：保留
“Ghost引导的负熵正则乘法权重更新”、
fast/slow压力记忆和事务Ghost，但在ready/feedback边界把reuse与prefix-frontier编译为0–15
tier，并把17个pressure bin整数权重只在真实recall后重建。普通单group、`n=1`在原
`max(64,4*n)`物理LRU窗口内单扫；低压`effective_pressure<=0.20`直接按LRU顺序，但实际删除
后仍登记Ghost，使低资源压力下贴近LRU、高压力时由在线学习接管。第三专家键已统一为
`prefix_frontier`，准确scoring contract为`pace.feedback-compiled-prefix-frontier-tier.v3`。

本轮同时修复D42/D43比较器语义，以及compiled/raw闭合、未知位置伪装为位置0、native重算tier
却不核对生产缓存、replay partial victim、state digest漏绑Ghost身份、diagnostic snapshot写状态
和LRU旁路伪`1e-12` blame等缺陷。第一次聚焦测试由最后一项触发`2 passed, 1 failed`；源码修复
后按原范围只重跑一次，`compileall`通过、`3 passed in 11.09s`、`git diff --check`通过。

随后的独立只读审计又发现并修复：先到prefix块的compiled frontier陈旧、第一版全request刷新
会使逐块lookup退化为`O(prefix²)`、残缺compiled marker/低压旁路可fail open、scheduler step与
snapshot不闭合、replay digest漏绑pending事务、native内外raw signals未闭合、comparison可混搭
版本shape，以及历史v1可被当前factory误重建。最终批量绑定只做一次`O(prefix)`编译，增量lookup
每次至多刷新dependent跨`1/2/4/8`的四个历史frontier；decision仍为`O(window)`。一次聚焦验证
通过：目标文件`compileall` exit 0、`16 passed in 12.11s`、`git diff --check` exit 0；没有运行
benchmark、heldout或原生A/B。当前`src+experiments` diff SHA为
`4b0e6a063de2f002af9804cc68f25611819aadcaef8f713118a65f0a1666d71f`。

纠正后的64候选source microbenchmark已由`Luna-max` tester只执行一次：固定单group、`n=1`、
pressure `1.0`，core 30,000 samples、coordinator/replay各10,000 samples，exit 0、stderr为空且
六组JSON完整。PACE v2的core mean/P50/P95为`45.805/32.859/88.826 us`，生产coordinator为
`108.200/80.501/212.526 us`，logical replay为`62.253/48.462/121.236 us`。第一次stdin空跑
仍是D54无效测量，不与本次结果合并。

本微基准只可作本地降本证伪：单次WSL2运行未绑核、未保留逐样本向量；`core_lru`只是取窗口
首元素的实现下界，不含PACE的严格校验和事务proposal，故其`710.61x` P95比值不是公平系统
结论。更重要的是，历史`45.438 us`来自云端Ubuntu replay LRU P95 `15.146 us × 3`，与本地
WSL2 synthetic core既不同层也不同CPU/调度环境，不能作为云端资格硬门；本轮已将它降级为
历史诊断参考。coordinator/replay相对各自LRU的P95比值`403.28x/132.07x`同样不冒充系统性能。
测量绑定`gzy@abf2d7c` dirty，`src+experiments` diff SHA为
`c4ea37523da4bc9cac4cb7f35e5395ca96e210ebd25cfb42fe41f065cd4b0e5f`。

随后尝试的per-decision typed-row候选通过`compileall`、`11 passed in 14.98s`和diff check；同一
WSL2命令中core P95降至`27.470 us`，但生产coordinator mean/P95升至
`130.483/245.240 us`，相对Mapping基线恶化`20.59%/15.39%`。未改代码的replay P95同期下降
`17.18%`，既暴露单次WSL噪声，也使coordinator逆向恶化更值得警惕。该候选按“不得把成本从
core搬到adapter”guardrail本地No-Go并已精确撤销；撤销后`src+experiments`和四个热路径diff
SHA逐字恢复为上述`c4ea...b0e5f`和`ceec...946f`，不把它写成云端或原生No-Go。

云端只读环境审计已完成：Ubuntu 22.04.5/Docker、Xeon Platinum 8352V、RTX 4090 24 GiB、
driver 595.58.03。登录base Python实际为3.12.4且没有vLLM；正式命令必须显式使用
`/root/miniconda3/envs/proj21-vllm`，其中Python 3.12.13、torch 2.11.0+cu130、CUDA 13.0、
vLLM 0.23.0，与本地同名Conda栈一致，但不能因此横比绝对时间。`lscpu/free`显示宿主
128 logical CPUs/2 NUMA/1 TiB RAM，但cgroup实际为`cpu.max=1200000 100000`（12 CPU配额）、
可在`0-127`迁移、`memory.max=96636764160`（90 GiB）且swap 0；本地则是WSL2、Core Ultra 9
185H、22 logical CPUs、单内存节点、15 GiB RAM和4 GiB swap；本地仓库在ext4，云端数据盘为
XFS/`/dev/md127`。云端唯一Qwen3-4B snapshot revision现场核对为
`1cfa9a7208912126459214e8b04321603b3df60c`，config/tokenizer-config SHA分别为
`8ba006f7...f8a`和`d5d09f07...101`。后续manifest必须同时记录host、cgroup quota、affinity、
NUMA、项目env绝对路径、模型/tokenizer SHA和文件系统，不能只抄`lscpu/free`或模型名。云端干净v1 clone仍为
`gzy=origin/gzy=abf2d7c`；旧`/root/autodl-tmp/proj21`仍停在`5a1727a`、落后121提交且有10个
修改及两个`.orig`，已原样保留。

云端同环境source配对已经完成。v1 `abf2d7c`与v2 `053cfd1`使用同一脚本SHA
`fe49bc86...ae8e3`、项目Conda、`PYTHONHASHSEED=0`、单核0、测量期关闭GC；两仓库前后均clean。
v2相对v1的PACE P95在core/coordinator/replay分别下降`94.690%/95.405%/63.305%`，排除了相对
v1的gross Python回归。第一次脚本SyntaxError在本地预检拦截；第一次云端v1命令又因LRUPolicy
导入位置错误在warmup前退出，均为无效run且未合并。有效pair仍是单次顺序source诊断，LRU P95
自身漂移`+5.09%/-17.65%/-7.29%`，并排除request绑定/ready/feedback成本；不能写成稳定P95、
系统吞吐、上下文或命中收益。

### v3 Fast执行计划（已完成）

`105d0a9`新clean云端worktree已经完成一次同Qwen3-4B action cost和一次canonical Fast。LRU与
v3使用同access、geometry、455块bounded模式、CPU 0、成本画像和模型snapshot；连续prefix最小
收益与净节省两门均失败，已停止。bounded Belady被流程错误地提前回放，但没有analyze或三方
compare；没有repeat、heldout、原生策略A/B、goodput或容量搜索。46项manifest SHA为
`e64eeb2d695665c346144d0cc71e703542ed9441829afe0649c3a889847d3bc7`。

### 历史执行入口（均已完成，不再执行）

Measurement Fast已经完成：bundle/baseline authority、物理连续prefix纯reducer、12篇本地原始论文
SHA索引、6维纯ranker、analysis-only事务replay adapter以及authority-bound单次Signal运行器/固定
裁决门已落地；新增四个测试文件最终`35 passed in 0.40s`（含纯合成authority-bound runner
dry-run）且目标`compileall`、`git diff --check`通过。运行器在LRU carry-forward不合格时于回放前
停止，失败自动删除staging，并固定不授权heldout/native。Luna-max只读审计发现的exact terminal、
事件单调性、chain原子提交、完整状态摘要、canonical bundle/lane和malformed physical reducer缺口
均已修复并补反例；bundle进一步区分policy replay的capacity/mode与后续native的
`--workload-gpu-blocks`，不为现有逻辑工件伪造原生命令。content-cap丢失prediction会显式计数。
审计还发现replay淘汰点的CPU占用
几乎恒为1，已改为
仅由过去clean-finish hit/miss更新的快慢EWMA压力，当前请求不能影响自身选择；生产路径尚未接入。
源码已形成并推送clean checkpoint `8b34937ba3ac58335d3f7085c219e9c553f7aa10`；云端隔离
worktree为`/root/autodl-tmp/proj21-structural-signal-8b34937`且clean。中间
`3e203ab` worktree已在核对新worktree后通过Git回收，没有删除历史v12或实验工件。

下一步只用冻结calibration access/LRU/oracle工件完成一次Signal Audit，要求candidate-family受限
rolling headroom整体至少`+0.50 pp`、高压力至少`+1.00 pp`，有效密集样本至少1,000且高压力覆盖
至少4/6场景。2026-08-05云端精确access可`stat`为`111,012,826 bytes`且一次前1 MiB `dd`成功，
并定位到精确LRU evaluation与cost profile/samples；但随后manifest SCP在0%、小JSON正文与目录读取
再次触发D187超时，仍不能闭合完整SHA。零字节临时文件和目录已删除，没有重生成、替换authority、
重跑LRU或生成candidate decision，故本项保持`N/A`。只有Signal门通过才允许接生产adapter并运行唯一
canonical逻辑点。

新policy聚焦正确性闭合后只运行一次冻结canonical逻辑固定点，直接继承LRU/Belady/cost authority。
Fast继续门为：连续prefix整体至少`+0.50 pp`、高压力至少`+1.00 pp`、至少4/6场景不退化、单场景
回退不超过`0.25 pp`、逻辑净节省为正且不低于LRU的90%、decision elapsed P95不超过LRU的3倍。
不满足即只允许一次diagnostic分类失败原因，不repeat、不调seed/rate/capacity、不看heldout。

### 立即停止条件

- 修改超出策略、replay、直接合同、聚焦测试和必要信号接线的范围；
- 继续调v6/v7/v8权重、utility常数或Ghost容量，或复活`ghost-pace.v1/v2/v3/v4/v5/v6/v7/v8`固定点；
- 追加seed/rate/8192、换容量或绕过任一已冻结双门失败；
- 重跑v11 candidate，调MPC tier/半衰期/先验/selector credit/Ghost容量，或把112个scatter token
  写成连续prefix、上下文扩展或吞吐收益；
- v12在clean finish前发布当前链或anchor关系，以token position、request/tenant ID、phase/scenario、
  next-use或未来长度评分，或把离线first-break标签送入策略；
- v12每content保存超过自身加4个上游anchor、选择时扫描窗口外resident/反向依赖图，或状态、pending
  chain/result、Ghost/shadow超过既有硬上限；
- v12的链锚proposal未在固定点同时提高continuous-prefix和净节省，仍继续扫`0/8/16/32/64` horizon、
  调常数、做v13式渐进修补、repeat或提前进入heldout/native/goodput；
- 复活v12、扫anchor horizon、调MWU/Ghost/pressure常数、做`ghost-pace.v13`、repeat或提前进入
  heldout/native/goodput；
- D187再次出现时重生成或替换canonical access/cost、猜测reviewed geometry、绕过冻结SHA，或把
  unreadable/N/A写成策略结论；
- Signal Audit读取heldout，或用静态token position/request/tenant ID、phase/scenario/未来标签、
  扫描窗口外resident，或把一跳AUC冒充滚动收益；analysis-only causal rolling adapter只允许在
  authority闭合后的calibration生成候选decision，oracle只用于外部分析，绝不进入policy对象或输入；
- v9改变v8候选集合、proposal、压力、Ghost责任或prefix-role含义，或需要request ID、
  phase/scenario、未来长度、窗口外victim状态；允许的唯一语义变化是utility改用opaque
  request-chain generation惰性衰减；
- access role、utility、生产/replay同义、事务责任或既有因果microtrace任一聚焦合同失败；
- 常见单group、`n=1`热路径重新构造逐候选metadata dict/wrapper、rank map或四份snapshot dict；
- 重跑已经通过的v8 source/canonical，或重跑未修改的LRU/Belady/cost；
- 重跑已经通过的v9 source，或canonical身份未绑定clean v9 checkpoint、冻结
  access/cost/capacity/model/CPU，或生成第二遍v9 decision来绕过第一次结果；
- 重跑v10 canonical，或用repeat、seed/rate/8192、换容量、heldout/native/goodput绕过v10双主门
  No-Go；
- v11把`token_start`静态位置直接作为保护tier、复活v6 frontier，或在clean chain finish前暴露
  当前请求support；
- v11 support包含scatter/miss、未来请求长度、next-use/fanout、phase/scenario、tenant/request ID，
  或production/replay无法从同一完整logical-group ready边界得到相同`L-i`；
- v11常见single-group/`n=1`不再单扫64窗、需要扫描full resident，或新增状态超过content 65,536、
  pending chain/result 4096及既有Ghost/shadow 512上限；
- v11聚焦正确性任一事务、rollback、multi-group、历史snapshot或生产/replay同义反例失败；
- 实现v10前未证明shadow状态只作反馈、不参与窗口外victim选择，或只靠更快压低prefix expert频率
  把结果收敛回LRU却没有连续prefix上行机制；
- v10仍使用v9纯度proposal，或resident shadow参与candidate排序、扫描full resident、把
  `scatter_hit`/miss-insert/absence当作连续prefix反事实收益；
- selected/applied未在terminal close逐字闭合便发布Ghost/shadow，或multi-group partial物理删除
  提前发布logical反馈；
- 同一chain两expert等损失仍改变相对权重，或shadow未经任何实际淘汰censor便跨重插入产生陈旧
  `prefix_hit`反馈；
- ledger打开后改变冻结v4 decision semantic、选择计时边界或policy持久状态超过`O(1)`；
- ledger行含request ID、phase/scenario、未来长度，或汇总不能闭合tracker真实计数；
- v4三态依赖未来request length、raw request ID、phase/scenario，或把unknown伪装成false；
- 新结构候选的受限rolling headroom未达到整体`+0.50 pp`和高压`+1.00 pp`，仍继续实现；或唯一
  Fast未达到同样连续prefix门、绝对净节省非正、净节省低于LRU的90%，仍继续repeat/调参；
- eviction-decision total-wall P95超过LRU的`3x`，或选择/每次decision临时空间超出
  `O(window)`，或新增历史状态没有硬上限、依赖full-resident扫描；既有有界key摘要与最多512项
  Ghost不冒充候选窗口，也不得用于读取窗口外victim；在
  `1–3x`范围内不得
  仅因变慢否决能显著提高上下文/吞吐/连续prefix命中的候选；
- 收益只来自未来信息、phase/scenario标签、窗口外逐对象状态或非事务feedback；
- 未取得专项Go就运行heldout、原生A/B、goodput、容量搜索、完整消融或最终矩阵；
- 把逻辑回放、成本代理、connectivity或diagnostic写成原生GPU/TTFT/E2E/goodput收益；
- 删除未完成摘要/SHA闭合或仍是唯一权威的工件；
- 身份、trace、tokenizer、geometry、容量、成本或公平A/B条件不一致。

### 下一步与停止条件

当前没有已授权的性能run。`ghost-chain-survival-evidence-gated-takeover.v1`已通过8点逻辑Fast，下一
唯一任务应在用户书面Go后选择一个最短Candidate验证：优先一次独立heldout适应性suite检查泛化，
或直接建立公平原生高压固定点，测量有效上下文扩展倍数与吞吐；二者不得同时展开。已有8点LRU、
trace、quality和成本画像不再重跑。

heldout若任一点低于LRU `-0.25 pp`、汇总不为正或两个Agent类场景不再为正，立即停止候选；原生
固定点若输出正确性失败、物理连续prefix不增、有效上下文扩展或吞吐无正收益，也立即停止。没有新
Go前不运行heldout、原生A/B、goodput、容量搜索、参数矩阵或完整消融。

## 2. Git与实验基线

- 工作流v2修改起点：`gzy=develop=origin/gzy=origin/develop=`
  `394fcdff171cae5cf182476964def540ace60c24`，起点工作树clean；
- 本轮策略改革以本地`gzy@d2c89d79b3586bfb496be5e4bf27c8a1ba2e4f4b`为实现起点；策略、
  回放、runner、聚焦测试和直接合同已形成并推送干净checkpoint
  `abf2d7c57fc92e535613905203f8ef2f59fa5f11`；本次云端Fast也严格绑定该commit，不得把
  `02831a5c`或云端旧脏树继续当成当前代码身份；
- PACE v2源码已提交并推送为`053cfd1f70a48295546a4e21639045018708f230`，首份状态记录为
  `e5bca19`；不得把v1云端工件或D54无输出空跑绑定成v2结果。既有WSL source结果仍只绑定提交前的
  dirty diff SHA，D61–D68修复后没有重跑性能命令；
- PACE v3长上下文frontier与unknown-position修复源码checkpoint为
  `105d0a9e28b712614a72badf1519c7135934694f`；source+experiments补丁SHA为
  `11e5134a7ab74488a69f585552cb5d723e6b02f3d74af18bd728e1ba305c6484`，含直接测试的聚焦
  补丁SHA为`e03cc53b60905c11ff0cba567233add10e05fa05eb6d0f654f1f109a2ef48846`；云端Fast已按双门
  失败冻结，工件见v3链价值报告；
- PACE v4 Prefix-Break反馈源码checkpoint为
  `ab54dc468cde63a64f60c3559fea0e85495913a0`；其Fast已双门No-Go。最小feedback ledger源码为
  `beacdbb74044f4c1cdd1125de8b67c92f1fb5469`，只增加默认关闭诊断，不改变v4选择语义；纯LRU
  冻结基线继续按只读carry-forward authority继承，不把baseline commit改写成v4/ledger commit；
- PCCL-v5事务链credit源码checkpoint为`7286276dabfa806062caf128eecd4e6c25ee9f53`，本地与
  `origin/gzy`已同步，云端使用同commit clean detached worktree；其唯一Fast已双门No-Go，工件
  目录`/root/autodl-tmp/ghost-pace-v5-fast-7286276`，目录manifest自身SHA为
  `84c56bd6a34dd12efd2edd52e4144ea31170ec7583309e2489d4ace57648742e`；
- v6实现起点为`525b9542aa5da4862f1458ae3c13bb6b70703fdc`，源码checkpoint为
  `0b12bd6e2a14b6b2ee117f9a87fffa34206a11fa`，本地、`origin/gzy`与云端Fast checkout已核对同一
  clean commit；实现aggregate SHA为`60640a0e...841c`。唯一canonical Fast已No-Go，工件目录
  `/root/autodl-tmp/ghost-pace-v6-fast-0b12bd6`，不重跑；
- 当前结构改革源码checkpoint为`1d124e4bee0c30a2d5c5b3bb2ff1ef6d4d413c80`，本地、`origin/gzy`
  与云端隔离worktree已核对同一clean commit；其唯一准入Fast已No-Go，紧凑结果目录为
  `/root/autodl-tmp/ghost-adaptive-prefix-admission-1d124e4`，不得重跑；
- ARC-LRU v2实现为`10abfc6`，Stage 1为`b796456`，Stage 0为`72a8230`；
- 本地`AGENTS.md`和`CLAUDE.md`必须逐字一致并由`.gitignore`排除。

实际状态始终以`git status --short --branch`和`git rev-parse HEAD`为准，本文不预写尚未发生的
提交或推送。

## 3. 工作流v2

优先级改为：核心正确性底线 > 可测量性能提升 > 当前最大瓶颈 > 比赛交付 > 工程完整性。

日常上下文只强制读取本地协作规范、本文和受影响模块直接合同；设计、回放、复现、progress、
analysis、handoff和排障手册全部按任务需要进入，不再每次完整读取。

验证分为：

| 级别 | 触发 | 范围 |
|---|---|---|
| Fast | 默认开发与首轮性能证伪 | 受影响测试/最小检查；文档只做目标链接与diff |
| Candidate | 固定点超过预设收益阈值 | 重复A/B、guardrail、受影响状态机正确性与失败路径 |
| Release | 最终候选、合并检查点或对外结论 | 全套单测/静态检查及最终候选实际触及的原生资格 |

五项硬门禁不降级：代表性输出正确、真实GPU完成才算命中、公平A/B身份一致、结果绑定最小
provenance、Git/凭证/进程/破坏性操作安全。restart、fault、concurrency、partial、MLT三模式、
完整审计和全量测试只在修改面或Release阶段需要。

遥测默认`summary`；每个性能方向只长期保留baseline、best candidate、last useful failure以及
命令、环境摘要、manifest和结果JSON。其他可再生raw日志或decision trace只有在摘要、SHA和
删除目标精确闭合后才清理。analysis只保存影响决策的证据，progress只保存稳定里程碑，普通
Fast迭代不更新canonical handoff。Release正式结论的全部失败/N/A、raw和审计索引仍完整保留。

多Agent默认不使用Spark：只读源码/文档可用`Terra-xhigh`或更低强度非Spark模型，日志、测试
和数值复核仍优先`Luna-max`；边界明确的实现型Coder优先`Sol-high`或更高强度。平台未暴露
对应模型时不静默降到Spark，由主Agent处理或明确记录实际可用模型回退。reader/tester的范围、
环境和证据闭合时直接采信，不重复同一审阅；只在关键高难代码、明显漏洞/矛盾/证据不足或后续
失败时做针对性复核。

## 4. 当前策略校准结论

固定身份为Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`、480请求、
`1,966,080` eligible prefix tokens、16 tokens/block和455块容量。ARC-LRU v2历史结论仍冻结：
bounded相对LRU只多`640`个连续命中tokens，旧选择elapsed多`4.8325 s`，旧估算净节省低
`4.7929 s / 6.682%`，因此不重做。完整历史见
[LRU/ARC v2/Belady报告](analysis/2026-08-03-policy-calibration-lru-arc-v2-belady.md)。

最新`0b12bd6` Ghost-PACE v6与历史v4/v5均用冻结`105d0a9`成本authority外部裁决：

| 策略 | 普通命中率 | 连续prefix命中率 | select总和 | decision wall总和 | 逻辑净节省 |
|---|---:|---:|---:|---:|---:|
| 冻结LRU bounded | 59.4434% | 59.4434% | 0.5363 s | 55.1320 s | +16.7740 s |
| Ghost-PACE v4 bounded | 60.1082% | 59.6427% | 6.4054 s | 60.9179 s | +11.2292 s |
| Ghost-PACE v5 bounded | 59.9845% | 59.4124% | 7.4365 s | 64.0867 s | +7.7819 s |
| Ghost-PACE v6 bounded | 59.6411% | 59.5101% | 14.0537 s | 70.1325 s | +1.8542 s |

v6相对LRU普通命中`+3,888`，连续prefix仅`+1,312 / +0.066732 pp`，低于`+0.25 pp`
门；净节省差`-14.919809 s`。total-wall P95比为`1.180624x`、fallback为0，3x guardrail
通过；但连续增益全部来自`multi_tenant +1,312`，分布在shift/adapt各`+656`，cold/learn/
recall和其余五场景均为0。Fast双门失败并已停止。结果只是逻辑回放与外部成本代理，
不能写成原生上下文扩展或吞吐。完整证据见
[Ghost-PACE v6改革、实现与Fast审计](analysis/2026-08-05-ghost-pace-v6-policy-reform-audit.md)。

历史`105d0a9`成本画像和total-wall口径的Ghost-PACE v3 Fast为：

| 策略 | 普通命中率 | 连续prefix命中率 | select总和 | decision wall总和 | 逻辑净节省 |
|---|---:|---:|---:|---:|---:|
| LRU bounded | 59.4434% | 59.4434% | 0.5363 s | 55.1320 s | +16.7740 s |
| Ghost-PACE v3 bounded | 60.1139% | 59.6183% | 6.3043 s | 62.5398 s | +9.5779 s |
| bounded Belady oracle | 60.6071% | 未分析 | 未分析 | 未分析 | 未分析 |

v3相对LRU普通命中`+13,184` tokens，连续prefix`+3,440 / +0.174967 pp`，但低于
`+0.25 pp`门槛；逻辑净节省差`-7.196160 s`，两门失败。total-wall P95为LRU的
`1.154380x`，3x guardrail通过。Fast **No-Go**，没有source-first full-trace reproduction、
Belady analyze、三方compare、repeat、heldout或原生A/B；不得重复该固定点。完整证据见
[v3/v4/v5 Fast与链价值审计](analysis/2026-08-05-ghost-pace-v3-fast-and-chain-value-audit.md)。

历史`053cfd1`成本画像和total-wall口径的Ghost-PACE v2 Fast为：

| 策略 | 普通命中率 | 连续prefix命中率 | select总和 | decision wall总和 | 逻辑净节省 |
|---|---:|---:|---:|---:|---:|
| LRU bounded | 59.4434% | 59.4434% | 0.6617 s | 67.8044 s | +3.8419 s |
| Ghost-PACE v2 bounded | 60.1082% | 59.3929% | 7.1827 s | 72.7835 s | -1.1981 s |
| bounded Belady oracle | 60.6071% | 60.5493% | 2.8899 s | 62.9408 s | +10.0385 s |

v2相对LRU普通命中`+13,072` tokens，但连续prefix为`-992 tokens / -0.050456 pp`，且逻辑
净节省差`-5.039932 s`，两项硬门失败。total-wall P95为`1.583793 ms`，低于本次LRU的
`1.644823 ms`，3x guardrail通过；这不改变Fast No-Go。comparison SHA为
`c19dc8abf9dda0ecad7b49317a558ed951bea7fe589f9b4b1cd67501d5572309`。不得重复、进入heldout
或原生A/B。

历史`abf2d7c`成本画像和Ghost-PACE v1 Fast为：

| 策略 | 普通命中率 | 连续prefix命中率 | select总和 | decision wall总和 | 逻辑净节省 |
|---|---:|---:|---:|---:|---:|
| LRU bounded | 59.4434% | 59.4434% | 0.6565 s | 67.7142 s | +4.3179 s |
| Ghost-PACE v1 bounded | 60.1164% | 59.6948% | 45.3008 s | 116.3980 s | -44.0611 s |
| bounded Belady oracle | 60.6071% | 60.5493% | 3.1569 s | 68.7738 s | +4.5985 s |

Ghost-PACE相对LRU的连续prefix增益为`+0.251465 pp`，P95 total wall为`2.041x`，两门通过；
净节省差为`-48.378986 s`，硬门失败。source-first三方语义重现通过，comparison SHA为
`887522d1f1582158769b03db0c86d36374e4451480f6270338db2ae4b3d7d88a`。不得进入heldout或
原生A/B。历史字段`decision_cpu_ns`及当前`decision_cpu`仍是`perf_counter_ns`选择墙钟，
不是进程CPU时间；当前净节省使用的是更完整的`decision_total_wall`。

## 5. 当前证据边界

仍未完成：

- current-SAVER native reference snapshot及逐decision 100%重现；
- PACE生产active-request sharing信号的原生收益，以及逻辑回放未覆盖的全access策略开销；
- 新候选同时在calibration和固定heldout超过LRU；
- 新策略原生A/B；
- 正式KV物理命中、平均访问延迟、有效上下文、SLO goodput和系统开销；
- 容量、完整消融、多模型、多KV group和多GPU/TP/PP矩阵；
- 在线压缩及真实crash-phase/orphan reconciliation。

因此正式性能仍为No-Go。工作流v2减少的是无关验证和重复留证，不改变上述事实，也不允许用
更少证据提高claim等级。

## 6. 恢复入口

1. 本文；
2. 受影响模块源码、测试和直接合同；
3. 架构任务看[设计](design.md)，策略任务看[策略合同](policy-contract.md)与
   [回放合同](policy-replay-contract.md)；
4. 准备运行时看[复现](reproduction.md)和[实验指南](../experiments/EXPERIMENT_GUIDE.md)；
5. 历史证据按[analysis索引](analysis/README.md)、[progress索引](progress/README.md)和
   [canonical handoff](../handoff/gzy/README.md)按需进入。
