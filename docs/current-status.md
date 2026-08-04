# DDL-SAVER 当前状态

> 最后核对：2026-08-05。本文是唯一动态状态入口，只保存继续工作必需的事实。稳定架构见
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

### 当前唯一任务

当前唯一瓶颈是`ghost-pace.v2`的**长上下文prefix-frontier信号尺度错误**。共享评分primitive把
位置保护定义为`max(0, 10 - 2 * position_blocks.bit_length())`，在16 tokens/block时从
`token_start>=256`起恒为0。canonical Fast中两个决定性错误victim位于token `1392/1408`，均
已有8次访问且处在64候选LRU窗口近最新端，却被高压力prefix专家主动逐出，造成shift/RAG和
multi-tenant连续prefix损失。比较器方向、生产/replay的max-evictability语义及事务反馈均没有
反转；这是输入tier尺度缺陷，不是在线学习没有活动。

当前书面 **Go** 只授权`ghost-pace.v3`长上下文frontier尺度修复：已知位置基础保护改为
`max(0, 10 - position_blocks.bit_length())`，同时升级scoring与compiled-state identity；保留
Ghost引导的负熵正则
乘法权重更新、fast/slow压力记忆、低压LRU旁路和高压学习接管。仍只用已观测信号，保持原
`max(64,4*n)`物理LRU窗口、常见`n=1`单扫和`O(window)`，不新增窗口外resident shadow或未来
长度。详细Fast结果、请求级根因及D75–D86见
[v2 Fast与Frontier修复审计](analysis/2026-08-05-ghost-pace-v2-fast-and-frontier-repair.md)。

该修复已形成clean源码checkpoint
`105d0a9e28b712614a72badf1519c7135934694f`：当前producer为`ghost-pace.v3`，scoring/
compiled-state合同分别为v4/v2，v1/v2均历史只读；replay history截断后显式
`position_known=false`。主审拒绝了把相邻prefix fixture拉开31块以掩盖tier饱和的首版实现，
恢复原单/多group测试后采用保留headroom的10-bit公式。Luna-max tester按冻结命令只执行一次
目标compileall（exit 0，4.14s）和10个聚焦节点（`10 passed in 11.56s`，外层16.59s）；历史
source-pair脚本另做一次syntax compile（exit 0，1.84s），并在源码中对v3 fail closed。没有运行
benchmark、canonical、heldout或原生A/B。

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

### v2 Fast执行计划（已完成）

环境证据纠偏、完整diff/合同审阅、聚焦正确性、源码checkpoint和同环境source配对均已完成。
当前书面 **Go** 只授权在`053cfd1`新clean云端clone上刷新一次相同Qwen3-4B/480×4096/1 RPS
低压action cost，然后登记一次相同canonical calibration Fast：同trace、arrival、geometry、
455块bounded窗口和新cost authority，baseline为LRU，bounded Belady只作oracle。连续prefix至少
`+0.25 pp`、`net_prefix_saved`严格高LRU、total-wall P95不超过`3x`且fallback/source semantics
闭合才可继续。任一失败立即No-Go；仍不授权repeat、heldout、原生策略A/B、goodput或容量搜索。
原生有效上下文、goodput/吞吐和物理连续prefix仍是最终优先级，但只有逻辑Fast和后续heldout
通过后才能分别申请原生Go。

### 下一步

源码与聚焦验证已经闭合。下一步只允许在新clean云端commit做一次同机source
counterfactual/复杂度检查，再刷新一次同Qwen3-4B/480×4096/1 RPS单PACE固定点action cost
（不是策略A/B），最后
登记一次相同canonical calibration Fast：同access、455 blocks、bounded、LRU baseline、
Belady仅作oracle，并使用新commit cost authority。主要指标为连续prefix，至少比LRU高
`+0.25 pp`；
`net_prefix_saved`必须严格高LRU，total-wall P95必须`<=3x`，fallback/source semantics/identity
必须闭合。任一失败立即No-Go；全部通过也只进入Candidate repeat，不自动解冻heldout或原生
A/B。

### 立即停止条件

- 修改超出策略、replay、直接合同、聚焦测试和必要信号接线的范围；
- 复活`ghost-pace.v1`当前固定点、追加seed/rate/8192或绕过其净节省失败；
- 新Fast固定点未达到`+0.25 pp`连续prefix或代理净节省不严格高于LRU；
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
  补丁SHA为`e03cc53b60905c11ff0cba567233add10e05fa05eb6d0f654f1f109a2ef48846`；尚无性能结果；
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
对应模型时不静默降到Spark，由主Agent处理或明确记录实际可用模型回退。

## 4. 当前策略校准结论

固定身份为Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`、480请求、
`1,966,080` eligible prefix tokens、16 tokens/block和455块容量。ARC-LRU v2历史结论仍冻结：
bounded相对LRU只多`640`个连续命中tokens，旧选择elapsed多`4.8325 s`，旧估算净节省低
`4.7929 s / 6.682%`，因此不重做。完整历史见
[LRU/ARC v2/Belady报告](analysis/2026-08-03-policy-calibration-lru-arc-v2-belady.md)。

最新`053cfd1`成本画像和total-wall口径的Ghost-PACE v2 Fast为：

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
