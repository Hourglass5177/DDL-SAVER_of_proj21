# DDL-SAVER 当前状态

> 最后核对：2026-08-03。本轮文档修改前本地
> `gzy=origin/gzy=40964acb62c71fdaf5a24d2bc15e28bde5fd7722`且clean；云端实验绑定
> detached clean `02831a5c4eb45b0588a2a0d785e651bfc40ad353`。v2实现为`10abfc6`，
> 后续状态、资格修复和README收口依次为
> `937e9b7`、`bf8f9a4`和`02831a5`，四个提交均已推送。本地`develop=358f48a`、
> `origin/develop=dd09edc`。已新增连续prefix与
> 净节省评估、固定alpha选择、heldout布局、修正后的SIEVE/ARC/value-density及
> prefix-density adapter、完整native reference snapshot物化/重现合同和CLI；旧bounded ARC
> 的窗口外状态越界已经用新稳定ID`arc-lru-window.v2`修复。相关两文件
> `103 passed`、全核心严格`200 passed`、module boundaries、repository hygiene、
> compileall、CLI help及`git diff --check`均通过；独立architect、tester和design复审均为
> `NO-BLOCK`，结论以§1.26最终记录为准。
> 用户随后明确要求继续预锁定实验。本轮已取得与相同Qwen3-4B/geometry绑定的raw原生成本
> 样本，并在同一访问流和455块容量下分别两遍运行LRU、v2 bounded、v2 full诊断和
> bounded Belady。v2 bounded相对LRU普通/连续命中仅`+0.0871/+0.0326 pp`，选择区间
> 累计多`4.8325 s`；估算净节省`66.9352 s`，低于LRU的`71.7281 s`共`6.682%`。
> 因calibration净收益门禁失败，v2当前路线No-Go，不进入heldout或原生A/B。bounded相对
> full连续命中高`5.7064 pp`且选择少约`59.000 s`；这只说明在本次prefix-chain跨模式诊断
> 中bounded的命中和选择elapsed均优于full。bounded Belady相对v2的continuous观测差为
> `+1.0734 pp`，不是硬上界；可证明的ordinary命中上界差为`22,240 tokens / 1.1312 pp`。
> 本轮没有current-SAVER native snapshot、vLLM策略A/B、吞吐、TTFT/E2E或有效上下文收益。
> 大decision trace在报告和SHA闭合后精确删除，云盘可用空间由约`28 GB`升至`41 GB`；
> canonical access/oracle、原生成本raw、manifest、evaluation和窗口摘要均保留。当前唯一
> 任务恢复为冻结证据并等待明确新任务；goodput、容量搜索、完整消融和最终矩阵继续冻结。
>
> 历史`origin/ljx-policy=732ab7f`曾以merge commit
> `6e23d966e06875aad7009a76e4e6c59862a8189a`合入。该合并提交的唯一一次
> Qwen3-4B、480×4096、1 RPS
> online/LRU connectivity已完成：两侧身份、trace、arrival、资源与LRU零学习门禁通过。
> 两侧CPU→GPU总恢复均为111 blocks/1776 tokens；其中online的SSD promotion子集为
> 104/1664，另有7个CPU-primary块，LRU的SSD子集为111/1776且没有CPU-primary块。
> online的TTFT/E2E更差，因此当前策略合并仍严格No-Go，但不能再误写为online总恢复较少。
> 两侧`promotion_execution_funnel`又都因缺逐key GPU source attribution及三类malformed
> aggregate event而无效，故直接raw事件虽可定位恢复probe，正式物理因果门禁仍未闭合。
> 本轮没有权威per-request same-boundary payload oracle，跨策略另有30个输出digest差异，
> 不能声称输出等价或正式性能收益；按停止条件不重试、不调参、不增加rate/seed。
> 历史工件`af97e2b`的代码tree已核对为与`732ab7f`相同（仅handoff不同），可用于解释
> 合并前策略行为，但不能替代后续合并树自身的性能资格。
> 最新数据面候选仍绑定`56ac237`，正确promotion shadow补跑绑定`9d3dd59`并严格No-Go；
> §1.18此前四条执行路线亦No-Go。6×4096 SSD资格、same-boundary正例`c947811`、原生合并
> 资格`db87c70`和v3起点`15e6b3b`已完成且不重做。
> 本文是项目动态状态的唯一权威入口。
> 运行结论仍绑定各自代码提交和原始工件；后续纯文档提交不自动继承新的系统证据。

## 1. 阅读顺序与事实层级

新成员或新对话按以下顺序恢复上下文：

1. 本文：当前完成项、证据边界、唯一任务和停止条件。
2. [设计文档](design.md)：稳定架构、状态机和失败语义。
3. [策略合同](policy-contract.md)：数据层与策略层的唯一接口。
4. [复现说明](reproduction.md)：安装、运行、门禁和工件要求。
5. [高级计划](advanced_plan.md)：优先级、分工和最终完成定义。
6. [当前阶段报告](progress/006-arc-lru-window-v2.md)：ARC-LRU有界窗口v2总结。
7. [当前交接](../handoff/gzy/2026-07-24-repository-closeout.md)：精确提交、工件和下一条任务。
8. 需要排障时再读[实验指南](../experiments/EXPERIMENT_GUIDE.md)和
   [排障手册](../experiments/BENCHMARK_PITFALLS.md)。

事实冲突时按“当前代码与原始工件 > 本文 > 当前analysis报告 > progress > handoff >
历史文档”处理。单元测试、WSL smoke和历史报告不能覆盖原生Linux的运行事实。

## 1.1 2026-07-26 数据层性能优化书面Go

用户已审阅并明确要求实施“性能优先的数据层整治计划”。本轮书面Go只解冻：

1. 当前`vLLM 0.23.0`与官方`0.26.0`的隔离兼容性/API/固定点比较；
2. `run`模式的promotion元数据热路径、SSD恢复、读写调度、准入和遥测局部优化；
3. Qwen3-4B同trace、同资源、同arrival的4096/8192固定点画像与A/B；
4. 与上述修改直接相关的聚焦测试、72项核心集合、静态门禁和最小原生功能资格。

本轮采用“激进但有护栏”：无复用/低压力点的TTFT、E2E或固定负载吞吐退化不得超过5%；
SSD真实复用点的p95 TTFT或固定负载吞吐至少一项改善15%，否则回退对应优化。正式
goodput边界搜索、容量搜索、完整消融、最终跨connector矩阵、顺序平衡和多seed继续冻结。
该门槛只约束§1.1的旧直接恢复候选；用户在§1.5之后明确把有效上下文、吞吐和真实命中率
置于TTFT之前，并书面接受以部分TTFT换取真实KV供给，因此不得再用旧5%规则否决
`e1345eb`。新候选仍须证明命中/上下文/吞吐至少一项实质收益，不能用该优先级掩盖纯开销。

不得删除或采样namespace/key/geometry/checksum校验，不得在完整job校验完成前发布CPU
ready，不得放宽真实GPU完成才计external hit、资源有界、取消/迟到完成和run/restart隔离。
压缩、部分层/头恢复不在本轮范围。direct GPU-SSD只在CPU-primary主线未达目标且画像证明
CPU为主要瓶颈时允许做隔离的public-API可行性研究；不得污染当前manager或修改vLLM源码。

## 1.2 2026-07-26 本地性能候选完成检查点

本轮以`7922c4465e470a4c1e85f2f812bcd09f6c1e20d5`为行动基线；本地代码候选已提交为
`5052004f2face83283472c79d6ee084009234c37`，尚未形成原生Linux/GPU性能收益结论。已完成：

- vLLM 0.23.0→0.26.0公开API审计确认不是小版本直升：`OffloadingSpec`配置、lookup
  `bool/None`→`LookupResult`、worker、schedule-end、pending-work及secondary抽象均断裂。
  因兼容迁移会变成本轮外的状态机重写，按受控升级门槛判定本轮`No-Go`，继续绑定0.23.0；
- run-slab load直接读入vLLM已预留但未ready的CPU primary rows，在完整job的
  header/key/group/geometry/short-read/CRC、取消和fault全部通过后才允许ready；删除
  job-sized staging和第二次CPU copy。restart仍使用独立staging及原提交语义；
- executor为foreground load保留read worker，空闲read只能在短grace后有限帮助store，
  write worker仍按有界burst防止写饥饿；queued cancel会立即移出deque并恢复队列容量；
- promotion最终revalidation仍在reserve前执行，但SSD residency以单锁
  `lookup_many_for_plan`批量采样；多secondary只probe尚未在更高tier命中的key，不跨step缓存；
- 性能默认MLT从`auto`改为`off`，直接使用已资格化的vLLM native transfer；`auto/on`继续
  作为显式MLT资格模式；
- `summary`按request/action/reason/target聚合高频policy decision/feedback，并保留
  `request_id`及逻辑计数供phase/state展开；LRU同样每请求flush，`diagnostic`逐事件合同不变。

独立审计过程中另外闭合了三类原有异常边界：run/restart pre-enqueue非`RuntimeError`会立即
回滚active-key lease和read-byte预算；summary feedback聚合器及phase归属按`event_count`
展开；LRU summary不再按唯一request ID线性积累。最终独立只读审计结论为`NO-BLOCK`。
当前最新验证为：

```text
python -m pytest tests/test_saver -q
90 passed

module boundaries: passed
repository hygiene: passed
compileall、saver_bench --help、run_competition_metrics --help、git diff --check：passed
```

本节是固定A/B前的本地检查点；后续原生结论见下一节，不能用本节的“尚未运行”覆盖后来的
原始工件。

## 1.3 2026-07-26 4096固定A/B结论与选择性回退

云端从两个clean detached worktree运行同一Qwen3-4B、同一v3低压力trace、同一资源和
1 RPS arrival的4096固定点。基线绑定`7922c4465e470a4c1e85f2f812bcd09f6c1e20d5`，
候选绑定文档检查点`3cb4e436b61ee533dc7101183505fd1eb60539dc`（代码为`5052004f`）。
两点均为480/480完成、0失败、commit/dirty、trace SHA、arrival、request/response、
token-LCP、资源和SSD物理往返门禁通过；最大dispatch lag分别为2.09/2.39 ms。

| 指标 | 基线 | 候选 | 候选相对变化 |
|---|---:|---:|---:|
| TTFT p50 | 171.557 ms | 171.386 ms | 改善0.10% |
| TTFT p95 | 363.961 ms | 369.316 ms | 回退1.47% |
| E2E p50 | 1020.254 ms | 1043.621 ms | 回退2.29% |
| E2E p95 | 1433.143 ms | 1477.274 ms | 回退3.08% |
| 固定负载吞吐 | 0.997589 req/s | 0.997848 req/s | 改善0.026% |
| SSD load mean | 35.159 ms | 26.808 ms | 改善23.75% |
| SSD load p95 | 83.141 ms | 52.092 ms | 改善37.35% |
| external-hit tokens | 16064 | 14784 | 下降7.97% |

低压力退化小于5%的护栏通过，但书面Go要求的“SSD真实复用点p95 TTFT或固定负载吞吐
至少改善15%”未通过。SSD内部load时延下降只作为定位信号，不能替代端到端核心指标。
因此当前候选判定`No-Go`并立即阻断8192、正式goodput、容量搜索、完整消融和最终矩阵。

物理对账显示两点完成恢复的唯一SSD key集合完全相同（198/198、交集198、双方独有0），
但promotion归属为48个请求对46个请求，7个请求的恢复块数不同，SSD promotion tokens为
11424对10032。跨run有32/480个输出文本SHA不同；它们与上述7个请求交集为0，双方自身的
请求身份、输出长度和完整性均通过。该差异按现有合同只能标记为数值路径diagnostic，
既不是已证实的payload损坏，也不能冒充same-boundary正确性证明。

原始工件位于：

- `/root/autodl-tmp/proj21-perf-ab-3cb4e43/ctx4096/base/`
  （`competition_metrics.json` SHA256
  `58a19b32aabf0ea7e75f155a0da7a2368ecbd22d81f5ad496f8f00df108b1962`）；
- `/root/autodl-tmp/proj21-perf-ab-3cb4e43/ctx4096/candidate/`
  （`competition_metrics.json` SHA256
  `4030f6505e47cfb7ef03427199afef2e01f82b53d911701d77b1ed5a0d9f3696`）。

8192 v3 bundle已在首个4096点前完成一次物化与真实tokenizer核验，trace SHA为
`a14bd4c01111c45f0c51a370072fe2dd70217ff184f4098fec3fabb2661e8b81`；没有用它启动任何
服务点。它只作为冻结工件保留，不构成继续运行授权。

选择性回退已经恢复job staging、全worker全局load优先、逐key/逐tier revalidation、
逐事件策略producer和MLT `auto`默认；只保留queued cancel立即释放deque容量、
run/restart任意pre-enqueue异常资源回滚，以及历史batched工件的`event_count` consumer
兼容。本地42项聚焦、77项全套与collect-only、module boundaries、repository hygiene、
compileall、两个关键CLI help和`git diff --check`均通过。后续一次4096 rollback确认结果
见下一节。

## 1.4 2026-07-26 rollback原生确认与本轮停止

回退提交`24d6f513b659d21000a8663f85f4146eb8670a05`已推送，并从clean detached
worktree`/root/proj21-rollback-24d6f51`在同一Qwen3-4B、4096 trace、资源、arrival和
显式MLT off配置下运行一次；没有重跑候选或启动8192。

rollback点480/480完成、0失败，commit/dirty、request/response、trace/arrival、token-LCP、
资源和SSD物理往返门禁全部通过，load/parse error为0。相对首个基线：

| 指标 | 基线 | rollback | rollback相对变化 |
|---|---:|---:|---:|
| TTFT p50 | 171.557 ms | 161.791 ms | 改善5.69% |
| TTFT p95 | 363.961 ms | 360.550 ms | 改善0.94% |
| E2E p50 | 1020.254 ms | 924.329 ms | 改善9.40% |
| E2E p95 | 1433.143 ms | 1335.076 ms | 改善6.84% |
| 固定负载吞吐 | 0.997589 req/s | 0.997343 req/s | 回退0.025% |

低压力5%退化护栏通过，且198个唯一SSD恢复key与基线集合完全相同。但逐请求/逐token归属
没有复现首个基线：rollback为46个promotion请求、10016 promotion tokens和14784
external-hit tokens，基线为48/11424/16064；rollback与候选也相差16 promotion tokens。
这证明单次run的调度/恢复归属存在变化，不能声称baseline-equivalent attribution，也不能把
本次延迟变化归因于保留的异常路径/consumer修复。现有物理key、门禁和自身输出完整性证据
同样不支持把它升级为payload损坏。

rollback与基线有24/480个输出SHA不同，只能保留为跨数值路径diagnostic，不是same-boundary
正确性证明。权威工件为
`/root/autodl-tmp/proj21-perf-ab-3cb4e43/ctx4096/rollback-24d6f51/`，
`competition_metrics.json` SHA256为
`b3cee76b56d5ceee751af75fabd77c9c5529fb461e8f7ec9b09130b3dcd41440`。
runner/vLLM/GPU进程均已退出，SSD payload已清理，worktree clean，SSH控制连接已关闭。

本轮到此停止：不重跑4096，不运行8192，不启动goodput、容量、消融或矩阵。当前唯一任务是
冻结上述原始证据并等待用户新的明确任务；后续若优化，必须先形成新的隔离设计和书面Go，
不能恢复`5052004f`候选或用增加run消除跨run差异。

## 1.5 2026-07-27 结构性数据路径审计与性能优先书面Go

用户已明确要求在上一条“直接恢复到primary”路线No-Go后重新全面审计数据路径，开创新的
结构性优化，并进一步指定验证顺序和比赛指标优先级：

1. 第一优先级为有效上下文扩展倍数、吞吐提升和物理缓存命中率；
2. 第二优先级为平均访问延迟；
3. 第三优先级为CPU、RAM、SSD和GPU资源开销。

本次书面Go只解冻：完成调用链/瓶颈审计，批量实现一条不重复`5052004f`失败路线的结构性
候选，并优先运行极少量直击瓶颈的固定性能诊断/A-B。不得把“少搬但少命中”单独当成成功；
候选必须优先证明物理命中覆盖、固定工作集可复用性或饱和吞吐的实质改善，再评价TTFT/E2E
和资源。每个小改动不单独跑大套测试；性能路线在关键指标未成立前只做最窄语法/启动检查，
达标并锁定最终结构后再一次性补核心正确性、资源释放和安全回归。

本次仍不解冻正式goodput边界搜索、容量搜索、完整消融、最终跨connector矩阵、顺序平衡或
多seed。任一固定诊断出现请求/trace/tokenizer、输出正确性、物理命中归属或资源硬上限失败
仍立即停止；不得为取得性能数字放宽namespace/key/geometry/checksum、完整块原子发布、
staged load、真实GPU完成计数或有界资源合同。

第一道供给上界诊断已在旧稳定提交`24d6f513b659d21000a8663f85f4146eb8670a05`
上闭合：除把adaptive首轮store probation从256 token提高到1024 token外，Qwen3-4B、
4096 v3 trace、1 RPS arrival、CPU 0.25 GiB、SSD 4 GiB、MLT off及480请求合同均与
rollback点相同。480/480完成、0失败，external-hit tokens从14784升至38544（+160.71%），
SSD→GPU完成key从198升至596；TTFT p50只回退0.50%，但p95从360.55 ms升至
457.50 ms（+26.89%），CPU core-seconds增加4.72%，峰值RSS下降2.11%，1 RPS固定点因
arrival限制不能说明吞吐改善。工件为
`/root/autodl-tmp/proj21-structural-probes/probation1024-24d6f51/`，
`competition_metrics.json` SHA256为
`7092378a27dde638c1110ddeedc0555492f5b4d3983199e5898d91c8f4199e31`。

该结果只证明“扩大真实可复用前缀供给”值得继续，不是最终收益claim，也不能把1024写成
最终参数。当前本地候选把canonical owner的store frontier从旧线性增长改为run/adaptive/
deferred路径的几何增长（默认factor 4，非性能路径保持旧线性语义），在admission后按
primary容量保留leading完整KV-group；run slab读取则按连续slot用有界`preadv`把原2N次
header/payload读取压成R次连续段读取。

第一版clean候选`950506cc07d1259b0f51ffcafab3134c3705c257`已完成同一4096固定点：
480/480完成、0失败，commit/dirty及connectivity门禁通过；相对rollback，external-hit
tokens `14784→17040`（+15.26%），SSD→GPU key `198→253`，TTFT p50/p95分别回退
3.23%/7.58%，1 RPS吞吐仍无解释力。SSD load p95从rollback的97.73 ms降到72.85 ms，
说明连续slot `preadv`应保留；但只让owner 2以后的frontier几何扩张，明显没有兑现1024
上界探针的供给收益。工件为
`/root/autodl-tmp/proj21-structural-probes/candidate-950506c-4096/`，
`competition_metrics.json` SHA256为
`ecdfc9fabd194eccd9b157dc551a14c35ae8b8f613f8758accecc0f63cb680fd`。

因此第二批候选把未显式配置时的性能路径首轮frontier从16提升到64 logical blocks
（Qwen block 16时为1024 tokens），后续owner继续几何增长并受leading完整KV-group容量
上限约束；restart、eager和非性能路径仍默认16 blocks，显式CLI继续覆盖。`950506c`
仅是可回溯的中间候选，不是最终性能结论。

第二版候选提交为`e1345eb9349c09e004327915f509313bb371bbc7`。同一4096/1 RPS点
480/480完成、0失败且全部connectivity门禁通过；相对rollback：

- external-hit tokens `14784→37456`（+153.35%）；
- SSD→GPU完成key `198→635`（+220.71%）；
- TTFT p50/p95回退1.82%/26.66%；
- CPU core-seconds增加3.49%，峰值RSS基本不变；
- 1 RPS实际吞吐差异+0.03%，仍只说明arrival-limited。

该点保留手工1024上界探针97.17%的external-hit tokens，因此首轮64-block供给和向量读取
组成当前锁定候选。用户明确接受以部分TTFT牺牲换取更大上下文供给和吞吐潜力；TTFT回退
不单独否决候选，但没有命中/上下文/吞吐收益时不得用该原则掩盖纯开销。工件为
`/root/autodl-tmp/proj21-structural-probes/candidate-e1345eb-4096/`，
`competition_metrics.json` SHA256
`74c0bed210ee7f0e4474bf5f155c9763a09ab550e73834a30587c191df3f0b23`。

同一4096 trace的2 RPS固定压力配对使用共同冷重算标尺
`300147.5427299738 us / 4096 tokens`。rollback与候选均480/480、0失败、精确arrival
通过并跟上输入，实际吞吐分别为1.9873/1.9861 RPS（候选-0.06%）；因此该点没有证明吞吐
提升，也没有证明吞吐伤害。候选external-hit tokens为16832，对照13264（+26.90%），
SSD→GPU key为575对199；TTFT p95回退43.39%，SLO-goodput回退4.30%。工件及SHA：

- rollback：
  `/root/autodl-tmp/proj21-structural-probes/rollback-24d6f51-rps2/`，
  `47b73b613732e7e53a2bdb4e0a9b1c1ca715cd9223a8514930856eb32502b72a`；
- candidate：
  `/root/autodl-tmp/proj21-structural-probes/candidate-e1345eb-rps2/`，
  `3bf2519ebc49bc8c9a5b7ddc416a8c2cf9032ec8404d559d5a905a5f9f8ab9b2`。

为避免把2 RPS的arrival上限误当容量，透明追加的单个4 RPS候选诊断虽480/480、0失败，
但精确arrival replay因dispatch lag超过250 ms失败；表面3.6627 RPS吞吐和其他指标全部
不得用于claim或配对。按立即停止条件，没有运行4 RPS rollback、8192或其他速率。作废
工件仅用于审计：
`/root/autodl-tmp/proj21-structural-probes/candidate-e1345eb-rps4/`，
SHA256 `f93a96dc2509c6b4a1d176e6f92dc4c4304012595e2724699d56220283c3334a`。
最终审计发现最初的leading完整KV-group容量clamp错误地覆盖了restart/eager/linear及关闭
admission的旧路径；现已将clamp严格限制为启用admission的geometric性能路径，并补齐
geometric完整group、旧路径oversized失败、性能/非性能默认值、run-slab向量读取、
`IOV_MAX`分批以及cancel/checksum/short-read fail-closed正反例。集中验证为关键三文件
36项、`tests/test_saver`全部87项通过，module boundary、repository hygiene、compileall和
`git diff --check`全部通过。该收尾修复只恢复非性能路径旧语义，未改变已经原生验证的
geometric性能路径，因此不重跑云端固定点。当前唯一任务是完成独立复审和提交；正式
goodput、有效上下文扩展倍数、容量、8192、完整消融和最终矩阵仍冻结。

## 1.6 2026-07-27 有效上下文与饱和吞吐诊断书面Go

用户已确认：优化KV缓存的首要目标是扩展更大的有效上下文和提高吞吐，允许为真实收益付出
部分TTFT。当前新Go只解冻以下顺序：

1. 形成并提交[结构性数据路径修复报告](analysis/2026-07-27-structural-data-path-fix-report.md)；
2. 只读审计现有effective-context、goodput和arrival replay调用链，先修复会导致假边界、
   右删失误报或客户端dispatch排队的测量缺陷；
3. 本地实现最小测量/数据路径修复并做聚焦验证；
4. 只有身份、same-boundary、物理恢复、资源和arrival门禁完整时，才在clean原生环境运行
   极少量固定诊断，以确定一个非右删失工作集边界和合法的饱和区间。

本Go不授权正式goodput搜索、容量搜索、完整消融、最终矩阵、顺序平衡或多seed。上次4 RPS
点因客户端dispatch lag破坏arrival合同，必须从runner/concurrency根因修复后重新建立独立
诊断，不能重用其表面吞吐。TTFT可以退化，但若没有有效上下文、合法吞吐或真实物理命中收益，
该退化仍视为纯开销。

本地测量链修复现已形成候选：

- exact replay升级为v2，在保留总dispatch-lag硬门禁的同时保存逐请求时钟链，并由consumer
  复算deadline唤醒、client semaphore排队、取得semaphore后到HTTP开始三段分布及总lag；
  v1、缺失/NaN/负值、长度/时序冲突和汇总篡改fail-closed；
- working-set prefix改为真实tokenizer严格等长token ID，首个KV block内高熵去重；
- `saver.capacity-boundary.v1`逐请求绑定request/run/prefix/role/token SHA，记录scheduler
  GPU-local边界、CPU/SSD key逻辑位置及真实GPU complete；
- runner从当前run原始事件逐请求对账GPU+external完整覆盖，SSD来源逐key要求唯一严格
  `ssd_store < ssd_load < 同request promotion ≤ capacity complete`，并与aggregate token和request集合
  精确对账；parse/foreign/失败/未知事件和合法0值误判均已闭合；
- 固定诊断与冻结中的正式capacity命令隔离，diagnostic artifact明确不能产生性能claim。

当前事件只能证明“固定点完整覆盖”，不能把覆盖短缺归因为容量耗尽。要形成
`capacity_exhausted`和有效上下文倍数，仍需权威的最终lookup终态、首个缺口、
`all_tiers_source_absent`原因及reference物化/静默期证据。因此本轮短缺统一
`invalid_measurement`且不具boundary资格。独立审计阻断并修复了正式working-set无nonce
误入probe、arrival汇总不可复算和正式schema/threshold污染。最终聚焦runner/manager回归
为32 passed，完整`tests/test_saver`核心集合为98 passed，module boundaries、repository
hygiene、compileall、关键CLI help和`git diff --check`通过，独立审计`PASS / NO BLOCK`；
随后首个原生fixed-fill8点绑定`978c124`并按门禁停止：client/output/resource/commit均
通过，但vLLM manager事件的有界`cmpl-{client_id}-0-{8hex}` envelope被oracle当成foreign，
16个scheduler事件均无法归属，point为`invalid_measurement`。没有external/demote/promote，
也没有启动追加工作集或吞吐点。局部候选复用现有same-boundary唯一有界解析器归一capacity、
promotion及aggregate request ID；unmatched/ambiguous继续fail-closed，32项聚焦和静态
门禁通过。独立复审进一步要求全部promotion也预解析并阻断额外foreign/失败事件；修复后
相关22项、静态门禁和独立审计`PASS / NO BLOCK`。

该修复以`3c177b2`推送后只复验相同fixed-fill8一次。ID门禁已经闭合：16个事件全部唯一
解析，foreign/parse/failure为0且aggregate一致；但物理覆盖仍失败。reference各有4080
GPU-local tokens，recovery的GPU-local和external均为0。worker完成24次GPU→CPU，24次
backing admission却全部因`backing_cost_unavailable`拒绝，故没有SSD store/load或
promotion。根因是资格诊断误继承`adaptive + deferred`性能默认，而fresh run没有成本样本。
按停止条件没有运行吞吐或更多fillers。当前唯一任务改为仅修复capacity-boundary诊断合同：
强制`all + eager`、记录requested/effective并验证正式路径仍为`adaptive + deferred`；
生产admission/SSD/codec/promotion状态机不改。局部审计闭合前不上云。

2026-07-27暂停检查点：上述第一阶段本地未提交候选已完成requested/effective合同、point
硬校验和22项聚焦/静态验证，但深层审计证明`all + eager`仍不足，故不得提交或上云。
Qwen3-4B的4096-token KV约0.5625 GiB，0.25 GiB CPU primary会原子拒绝完整prefix；同时
`all/eager`不自动赋予SSD backing，oracle也尚缺同run `ssd_store_complete`前置链。
明天唯一任务是完成诊断专属CPU geometry auto-bump、严格限于
`capacity-boundary-v1 + run + eager + all + diagnostic + SSD>0`的force-SSD backing，
以及实际恢复key的`store→load→promotion→complete`逐key门禁。全局`all`和正式路径不改；
完整reference store manifest尚未实现，不能声称完整工作集均已backed。

2026-07-27继续工作已闭合上述本地任务。capacity诊断现在只接受本地HuggingFace配置解析的
KV geometry，按一个完整reference prefix加`max(8 blocks, 10%)`头部空间计算最低CPU
primary容量，并同时记录requested/effective/minimum、block和dtype证据；非capacity路径
不调整CPU预算。`diagnostic_force_ssd_backing`由spec严格限制为
`capacity-boundary-v1 + run + eager + all + diagnostic + SSD>0`，普通`all`、formal、
restart和same-boundary保持原语义。异步SSD store/load事件不伪造request ID；runner在当前
run原始事件内以认证capacity completion的物理key建立唯一恢复请求归属，并只接受唯一严格
`store < load < 同request promotion ≤ capacity complete`链。缺失、迟到、重复、失败、
load rejected、foreign promotion或跨请求key均fail-closed。

coder与tester分别执行同一受影响的三个测试文件，均为`46 passed`；tester另确认compileall
和`git diff --check`通过。最终独立只读审计为`NO-BLOCK`。这仍只是本地合同资格：尚未进行
本候选原生复验，完整reference backing manifest也未实现，不能声称完整工作集已backed、
容量边界、有效上下文倍数或性能收益。代码与本地证据检查点为`61d79c4`，文档closeout为
`2c8b697`，均已推送到`origin/gzy`。下一步只允许在clean原生worktree复验一次相同
fixed-fill8。任一身份、输出、资源、server contract或逐key物理链失败立即停止。

2026-07-27原生fixed-fill8已严格只运行一次并按门禁停止。远端从GitLab fetch后建立
detached clean worktree`/root/proj21-capacity-5f4e1bf`，绑定
`5f4e1bfa1931a949c26bf39b1aed5c6df03cfcb2`；RTX 4090 24 GiB、driver 595.58.03、
12 CPU quota、90 GiB memory cgroup、vLLM 0.23.0、torch 2.11.0+cu130和Qwen3-4B
snapshot身份通过。原生三个受影响测试文件为`46 passed`，module boundaries、repository
hygiene和clean worktree通过。

同一8×4096、requested CPU 0.25 GiB、SSD 4 GiB、MLT off、seed 42单点正确启用新合同：
server contract全部通过，CPU effective/minimum为`0.61962890625 GiB`，geometry为本地
HuggingFace bfloat16、147456 B/token、256 reference blocks和282 reserved blocks；
effective `eager + all + diagnostic + force-SSD`与caller requested值均有记录。输出、请求
身份、prompt/output SHA和资源门禁通过。

但point正确fail-closed为`invalid_measurement`，故没有继续任何实验：

- aggregate `external_hit_tokens=24592`，逐请求拆分为reference 0的一块CPU 16 tokens，加
  recovery 2–7各4096 SSD tokens；recovery 0和1均为0，物理覆盖不是8/8；
- 6个实际SSD恢复各256 keys均有唯一严格
  `store < load < 同request promotion ≤ capacity complete`，无foreign、rejected或失败
  SSD事件；这只证明6条链，不能用aggregate替代缺失的两条；
- raw账本为18个成功store terminal（2276 completed blocks、5,369,757,696 B）、6个成功
  load（1536 blocks、3,623,878,656 B）和456个成功eviction（1,075,866,336 B）；
  SSD读写指标分别与store/load completed payload字节和一致。按key事件时间重放后的终态为
  1820 records，以每record 2,359,356 B计为4,294,027,920 B，低于4 GiB 939,376 B；
- recovery 0到达时最后三个、recovery 1到达时最后两个store terminal尚未完成。当前
  workload只有固定0.5秒等待，没有完整expected-key store quiescence/barrier，因此存在
  未闭合的全局后台发布重叠；但缺少expected-key到store terminal归属，晚事件也可能包含
  miss后的重新store，不能把recovery 0/1的miss确定归因于发布竞态或容量；
- Qwen3-4B单个4096-token prefix payload约0.5625 GiB，8份约4.5 GiB，4 GiB SSD本就
  无法同时完整resident。该事实解释容量压力，但当前缺最终lookup原因和完整manifest，
  仍不得标记`capacity_exhausted`或形成context factor；
- vLLM对4096-token请求正常将最大APC命中限制为`num_tokens-1`再按16对齐，即4080。
  reference 0另从CPU恢复尾部16 tokens，被现有显式reference合同标为
  `external_load_on_reference`；其他reference也只报告4080 GPU-local。后续设计必须明确
  “GPU reference”是按vLLM可缓存边界还是要求隔离外部层，不能为过门禁直接放宽oracle。

runner删除了未设置retain的run-mode SSD目录；保留工件的哈希可复核，但`MANIFEST.sha256`
中5个已清理SQLite/namespace/run-slab条目无法事后读取，因此SQLite/文件账本为`N/A`，
不能声称完整文件reconciliation。shared mmap cleanup记录1个owned mmap已删除且无错误，
远端无活动vLLM/SAVER进程；server log仍有vLLM内部force-kill一个remaining process和
`resource_tracker`一个semaphore警告，按既有纪律单列cleanup caveat，不归因为SAVER泄漏。
SSH已关闭。

## 1.7 2026-07-27 benchmark-first结构优化实施Go

用户已审阅并明确要求实施新的benchmark-first计划。本Go的目标优先级固定为：

1. 最大可持续完成请求吞吐、output/total token吞吐及有效上下文扩展；
2. 真实物理KV命中率；
3. 平均访问延迟与TTFT/E2E分布；
4. CPU、RSS、SSD I/O及其他资源；
5. 工程、防御和兼容性。

开发期允许把raw request/token throughput作为第一诊断指标，并允许以部分TTFT换取可解释的
吞吐或有效上下文收益；正式比赛结论仍必须同时报告固定SLO下goodput，不能用raw吞吐替代。
本Go首先只授权以下本地实现和有界原生诊断：

- 修复exact replay把首token误计为完整请求、窗口混入首arrival/尾部排空、right-censor和
  client semaphore排队伪影的测量缺陷；
- 用真实Qwen3-4B tokenizer与AttentionSpec geometry物化2048/4096/8192专用性能工作负载，
  显式使用2032/4080/8176可缓存边界并按KV bytes选择工作集；
- 将完整输出oracle、request/response身份和详细物理账本移到计时外，把performance路径的
  高频JSON、重复逐key复核和全表backing扫描作为画像后的优化候选；
- 本地聚焦验证和独立审计通过后，只运行一次校准及预先锁定的少量相邻压力/工作集固定点。

初始固定点必须满足：完整流结束、合法finish reason、权威usage和100%正确输出；semaphore
queue p95不超过1 ms且p99不超过5 ms，deadline wakeup和总dispatch p99不超过5 ms；身份、
物理恢复、资源和账本合同全部通过。任一失败均为`invalid_measurement`并立即停止。

只有两个相邻且非arrival-limited的压力点均证明raw request或total token吞吐至少提升10%，
或有效上下文边界至少提升一个几何档且不低于APC的1.25倍，同时SLO-goodput不低于基线
95%，才允许继续相应结构路线。内部SSD时延、syscall数或命中供给改善而端到端吞吐不足5%
时立即判`No-Go`。正式goodput/容量边界搜索、完整矩阵、顺序平衡、多seed和完整消融继续
冻结，须在固定点闭合后获得新的书面Go。

当前唯一任务是先闭合测量真实性与专用工作负载；在此之前不修改SSD/codec持久化状态机，
不重跑已作废的4 RPS点，也不把`e1345eb`的命中收益重新包装成吞吐结论。

本地实现已闭合，尚未形成原生性能结论：

- exact replay升级为`saver.exact-trace-replay.v3`；逐请求只有唯一`[DONE]`、合法
  finish reason、权威usage、精确输出token数和非空正文SHA全部一致才算完成；超时单独计入
  right-censored。主吞吐窗口为首个实际dispatch到最后完成/失败/截尾，另报告去掉显式
  warmup请求的steady-state req/input/output/total-token吞吐；
- consumer从逐请求时钟复算client semaphore queue p95/p99、deadline wakeup p99和总
  dispatch p99；固定RPS诊断只运行显式`--throughput-diagnostic-rates`，不调用搜索，首个
  point门禁失败立即停止；
- working-set使用真实tokenizer整数prompt和served-model KV bytes；2032/4080/8176可缓存
  边界、工作集token数、最小payload与SSD可行性进入`workload_contract`，缺合同不再从原始
  prompt长度虚构有效上下文；
- capacity diagnostic为cold materialize请求认证稳定ID，manager只在该诊断请求上分别累计
  scheduler requested keys和primary实际selected keys。runner仅在final requested集合的每个
  key都有本run成功`ssd_store_complete`后发送recovery；reference复用既有promotion bypass，
  只接受vLLM正常GPU APC边界，不引入生产逐key热路径判断。

当前最终核心集合为`120 passed`，module boundaries、repository hygiene、compileall、
两个关键CLI help和`git diff --check`全部通过。独立tester指出的cacheable off-by-one、
working-set误报、right-censor和正文缺失四项已修复；独立auditor进一步发现并推动补齐
SAVER专属SSD preflight调用层和`phase=all`越级拒绝的直接回归，最终总评为`PASS`。

下一步只允许提交该本地测量检查点，并在clean原生环境先跑一个SSD可容纳的固定working-set
资格。该资格失败立即停止；通过后才可跑预先锁定的极少量固定RPS点，仍不得启动正式搜索
或矩阵。当前没有吞吐提升、有效上下文倍数或容量边界的原生新结论。

`d32dd7d`推送后建立clean worktree`/root/proj21-bench-d32dd7d`，云端同commit 120项核心
测试和静态门禁通过。随后只运行一个SSD可容纳的6×4096固定资格点，没有搜索。point在
recovery前以`incomplete_store_manifest`失败关闭：4096-token materialize实际分两批暴露
256个完整store blocks，而旧finalizer错误按APC的255-block/4080-token可复用边界验收；
prefix 1–5第二批primary还会在CPU背压时返回`None`，旧合同又过早记录conflict。

原始工件证明这不是可以忽略的半量store：已完成11×128个SSD store，目标为6×256，barrier
停止时恰缺最后128个异步terminal，未发送任何recovery。修复候选因此把三层分账：
scheduler requested集合定义完整物化目标，primary-selected只作诊断，当前run成功
`ssd_store_complete.completed_key_ids`才是SSD覆盖权威；4096 store目标为256，APC/recovery
边界仍为255/4080。primary `None`不再提前接受或拒绝，而由barrier等待完整requested覆盖，
缺失到deadline仍失败。该修复不改SSD/codec/promotion状态机；53项受影响聚焦和122项完整
核心测试、全部静态门禁通过，独立auditor最终`PASS`。下一步只提交推送该局部修复，再用
相同6×4096固定资格复验原失败命令一次；若仍失败立即停止，不运行吞吐。

局部修复已提交推送为`be43a51aab540f23be3541f55fbfd506b944daa1`，云端新建detached
clean worktree`/root/proj21-bench-be43a51`并通过53项受影响测试和静态门禁。相同6×4096
固定资格只复验一次，旧oracle误判已消失：6个final manifest均成功记录256 requested keys，
其中prefix 0 primary-selected 256，prefix 1–5各128。barrier等待30秒后仍只有1408/1536
requested keys获得本run成功SSD completion；prefix 0–4覆盖256/256，prefix 5只覆盖
128/256，缺失集合精确等于其未被primary接纳的后半128 keys。因此point继续
`invalid_measurement`，未发送recovery、未运行吞吐。

该结果把下一短板定位为capacity诊断CPU staging geometry/调度，而非oracle、SSD容量或异步
等待长度：当前auto-bump为281 blocks（约0.617 GiB），只能容纳一个256-block store prefix
加10%余量，不能在前一128-block SSD cascade仍持有CPU引用时接纳下一完整prefix。候选方向是
仅在capacity诊断中把staging下限改为“完整store prefix + 明确的最大在途store批次”，或
隔离materialize/reference的CPU驻留；不能降低1536-key门禁或把128-key partial当成功。
相同物理失败已连续出现两次，按停止条件不再复验、不进入吞吐。当前唯一任务恢复为冻结
工件并等待新的明确设计/实现指令；正式goodput/容量搜索/矩阵继续冻结。

## 1.8 2026-07-27 staging修复与性能优化续行Go

用户明确要求全面修复、重新测试并尽最大努力提高性能。本Go解除上一停止点对本地设计与
新的代码检查点的冻结，但不授权降低物理门禁，也不直接解冻正式搜索或最终矩阵。执行顺序
固定为：

1. 仅在capacity-boundary诊断中修复CPU staging geometry，使完整store prefix与有界在途
   store批次可同时容纳；不得改变正式性能点CPU预算或SSD/codec/promotion状态机；
2. 聚焦测试、完整核心回归和独立审计通过后，以新commit在clean原生worktree只运行一个
   6×4096固定资格；1536 requested keys必须全部具有本run成功SSD store，随后每个recovery
   必须闭合store→load→promotion→GPU complete；
3. 资格通过后才运行预先锁定的少量固定RPS诊断，先测基线再测候选，不执行RPS搜索、容量
   搜索、多seed、顺序平衡、完整消融或最终矩阵；
4. 只有端到端raw request/total-token吞吐、有效上下文或SLO-goodput显示可解释瓶颈，才实现
   一项结构性热路径优化；内部计数改善而端到端不足5%则停止该路线。

当前唯一任务是闭合第一项CPU staging修复。下一步是reader/architect复核公式后由coder
局部实现，tester和auditor独立复核。立即停止条件仍包括：requested或SSD completion不完整、
任何身份/输出/资源/因果门禁失败、30秒stall、无真实GPU恢复、资源无界，或固定压力点不可
复现。正式goodput、容量搜索、完整消融和最终矩阵继续冻结，须另行书面Go。

## 1.9 2026-07-27 staging本地候选

reader与architect复核证明，不能把本次观测到的128-block调度批次硬编码进CPU容量公式：
未显式绑定的运行时批次不是可审计上界。当前本地候选改为逐prefix隔离：

- 每个`capacity_warmup_i`成功返回后，runner必须等待该prefix的final requested manifest
  全部获得当前run成功`ssd_store_complete`，之后才允许`reference_i`或下一prefix；
- recovery前的全工作集barrier继续保留；任一客户端失败、manifest冲突、store失败/
  rejected、非法事件或timeout均在reference前fail-closed；
- capacity诊断CPU下限从APC的255-block/4080-token边界改为完整materialization
  `ceil(context_len / block_tokens)`，4096-token点为256 blocks。逐prefix drain后不再添加
  未被合同约束的10%或128-block经验余量；
- 新几何和`per-prefix-ssd-store-manifest-v1`策略进入server contract、single-result和
  competition consumer；正式性能CPU预算及SSD/codec/promotion/vLLM状态机均未修改。

coder聚焦结果为8项通过及受影响文件41项通过；tester独立复核41项、14项contract和9项
capacity lifecycle全部通过，module boundaries、repository hygiene、compileall及
`git diff --check`通过。随后本批次唯一一次完整核心回归为`124 passed in 6.82s`。当前
独立auditor额外5项负例通过并总评`PASS`；两项仅涉及人工篡改工件的低风险加固，不存在
未篡改真实run的假接受路径，本轮不继续增加防御代码。候选仍未提交、未推送、未原生验证，
不能声称1536-key闭合、有效上下文、吞吐或性能提升。下一步是提交推送，并在新的detached
clean worktree只运行一个相同6×4096固定资格；失败立即停止，成功才进入预锁定的极少量
固定RPS诊断。

## 1.10 `eced25b`原生资格失败关闭

本地候选已提交推送为`eced25b9913b510cfbcada8c358c3e8982b06150`，本地HEAD、
`gzy`和`origin/gzy`对齐且工作树干净。云端建立新的detached clean worktree
`/root/proj21-capacity-eced25b`；原`5a1727a`脏工作树及未知修改未被reset、clean、stash
或覆盖。原生8项故障聚焦及两项静态门禁通过，环境/模型/tokenizer身份另存preflight工件。

只运行一个与上一轮相同的6×4096、CPU requested 0.25 GiB、SSD 4 GiB、MLT off固定资格。
新CPU合同按设计为256个完整materialization blocks，第一prefix的两次128-block
GPU→CPU均成功，final manifest为requested=selected=256；但runner随即在客户端原地等待
逐prefix SSD barrier，30秒内`ssd_store_complete=0`，因此以TimeoutError fail-closed。
没有发送reference/recovery，没有external hit、吞吐或性能点。

这否定了“materialize后立即静默等待”的编排假设：SAVER的SSD cascade并非仅靠后台线程
独立推进，至少还需要后续scheduler/connector进展回调。当前资格失败后已按门禁停止，未重跑
且未进入固定RPS。远端无活动vLLM/SAVER进程，run-mode SSD payload已清理；vLLM内部
force-kill和一个semaphore `resource_tracker`警告继续单列cleanup caveat，SSH已关闭。

当前唯一任务恢复为只读追踪CPU完成到SSD任务提交的准确调用链并形成下一编排设计；在新的
书面Go前不实现、不提交第二候选、不再上云。正式goodput、容量搜索、完整消融和最终矩阵
继续冻结。

## 1.11 2026-07-27 scheduler progress修复Go

用户已明确要求继续全面修复和性能优化。本Go只解冻一个新的代码候选和一次原失败复验：

1. capacity诊断可使用显式`progress`请求推进vLLM scheduler；该角色必须有稳定ID、run nonce、
   prefix和attempt身份，并在lookup/store两侧保证零KV key、零external load、零promotion；
2. progress循环同时受原30秒immutable deadline和显式最大attempt约束，一次只允许一个请求；
   每次请求必须成功、身份匹配且不产生cache hit。禁止固定sleep、无限dummy或直接调用跨进程
   manager私有方法；
3. 每个prefix仍要求完整requested manifest和本run成功SSD terminal，recovery前总barrier及
   store→load→promotion→GPU complete逐key因果门禁不变；
4. 本地聚焦、完整核心、静态门禁和独立审计通过后，只在新clean commit复验一次相同
   6×4096 fixed资格；失败立即停止，不重跑；
5. 资格通过后才解冻预先锁定的极少量固定RPS基线/候选诊断。仍不允许RPS搜索、容量搜索、
   多seed、顺序平衡、完整消融或最终矩阵。

当前唯一任务是闭合progress零污染合同并完成本地候选。下一步由reader/architect复核后
coder局部实现，tester和auditor独立复核。任何progress产生store/load/external、身份不一致、
资源无界或原生store/recovery门禁失败均立即停止。

本地候选现已闭合。`progress`固定为1-token prompt与14-token output，总长度15小于
16-token KV block；capacity connector绑定后直接返回`(0, False)`，manager只允许空集合
回调且逐请求记录唯一scheduler tick与complete，任何真实lookup/store/load均fail-closed。
runner按`run nonce/prefix/attempt`生成稳定ID，在同一30秒不可续期deadline内串行执行且
最多64次，逐次核验HTTP、request/response ID、权威usage、零cached token及唯一
boundary/tick/complete事件。progress证据单列，不进入请求数、TTFT/E2E或吞吐样本。

reader与architect分别复核调用链和设计；coder聚焦实现；tester最终验证58项聚焦、
127项完整核心、module boundaries、repository hygiene、compileall与diff检查全部通过；
auditor结论为`NO-BLOCK`。审计提到64次耗尽、整段deadline耗尽和完整混合因果链没有额外
专门单测；这些是非阻断覆盖缺口，本轮不为低概率人工路径继续增加防御测试，唯一一次原生
6×4096复验将直接验证真实链路。当前仍没有新的性能提升结论。下一步只允许提交推送并在
新detached clean worktree运行该固定资格；任一progress或原物理门禁失败立即停止。

代码和本地证据已提交推送为`9602b3083526607ab314f43b20ed610f24c17f19`，本地HEAD、
`gzy`和`origin/gzy`对齐。云端新建`/root/proj21-capacity-9602b30` detached clean
worktree；同commit的58项聚焦及静态门禁通过。唯一一次相同6×4096资格已经通过：
6个prefix各只需1次progress，累计requested/completed SSD keys依次为
256/512/768/1024/1280/1536且全部相等；6个recovery均为0 GPU-local、4096 SSD→GPU
tokens，aggregate为24576 tokens、1536 demote/promote keys，逐key因果、request envelope、
输出、资源和commit/dirty全部通过。point SHA为
`90b92b80a8d3ae39b0294677b11f8f01c2a60efa5c1330f0b2240be1d94260f3`。
这是资格证据，不是容量边界或性能提升。

按本Go预先锁定下一步且不再自适应选择：只运行4096-token、80请求、相同资源和seed的
`native,saver-offload`固定吞吐诊断，rates严格为`2.0,3.0 RPS`、每点一次、mode顺序given、
baseline为native。2 RPS用于连接历史无饱和点，3 RPS用于取得首个更高但非旧无效4 RPS的
压力画像；不运行4 RPS、8192、搜索或额外确认。任一点arrival、输出、SLO、资源或物理证据
失败立即停止整个诊断。

该命令按设计在`native@3 RPS`记录point后停止：2 RPS为80/80、1.9794 raw RPS、
SLO fraction 1.0；3 RPS仍80/80、2.9317 raw RPS且arrival/输出/资源有效，但1秒TTFT
SLO fraction仅0.775，故goodput为2.2721 RPS。没有运行任何SAVER点。该结果暴露了上述
停止语义的测量缺陷：SLO不通过是合法的baseline饱和观测，不是数据无效；若因此阻止同trace、
同rate候选，永远无法回答缓存是否跨过baseline SLO边界。

基于用户“先改进测量、再优化”和持续全面性能优化的书面指令，本Go现只修正这一分类边界：
允许补齐同一已物化trace SHA、相同资源和`2.0,3.0 RPS`的`saver-offload`配对点；native
不重跑，recompute profile固定复用已通过的4096-token/302689.1034 us calibration。
candidate的SLO通过/失败均作为结果记录；只有arrival、请求/响应、完整输出、资源、commit/
dirty或真实物理复用证据失败才立即停止。仍禁止新增rate、seed、8192、搜索、容量或矩阵。

同一trace与资源下的SAVER配对点已经补齐，二者均80/80、零失败、arrival/输出/资源和真实
SSD物理复用通过。2 RPS为1.9823 raw RPS、SLO fraction 1.0；相对native的raw和steady
吞吐仅提高0.15%左右，属于arrival-limited平坦区。3 RPS为2.9736 raw RPS、SLO fraction
1.0、goodput 2.9736 RPS；相对native的raw吞吐提高1.43%，steady raw吞吐提高1.49%，
raw/steady SLO-goodput分别提高30.88%/31.44%，TTFT p50/p95/p99分别下降
42.93%/49.23%/46.80%。这证明候选在一个固定压力点上跨过了native的1秒TTFT SLO，
但单次、未顺序平衡的诊断不能证明最大可持续goodput边界，也不能把全部收益归因于SSD数据层。

两个SAVER点均有真实SSD因果证据：2/3 RPS的external hit分别为4880/3104 tokens，
SSD→GPU完成分别为241/129 keys。与此同时，物理搬运放大分别为11.23×/16.26×；
2 RPS约写1.253 GB、读0.720 GB，3 RPS约写0.722 GB、读0.458 GB。store policy存在大量
`first_request_probation_limit`拒绝。`external_ready_tokens`只表示CPU primary lookup
命中，不是SSD lookup-positive，不能与external hit直接相减推断SSD损失。当前性能短板已从
“门禁无法运行”收敛为
“有收益但SSD写入、GPU→CPU搬运和最终复用之间效率偏低”。

当前唯一任务调整为两步且仍属于开发期：第一，修复fixed-throughput runner，把
`measurement_valid`与`sustainable/SLO passed`分离，合法饱和点必须继续完成配对，而
arrival、身份、输出、资源、commit/dirty或物理证据失败仍立即停止；正式goodput搜索语义
不得改变。第二，只读审计上述11–16×搬运放大和GPU→CPU/SSD backing复用效用，只有找到不修改vLLM、
不伪造命中且预计能改善raw吞吐/有效上下文/命中率的明确结构性切点，才实现一个候选并运行
最小固定性能诊断。正式goodput搜索、容量搜索、8192、完整消融和最终矩阵继续冻结。

只读源码和既有3 RPS原始JSONL对账已完成，不新增实验。2461个GPU→CPU blocks最终产生
194个真实CPU→GPU blocks，其中129个来自SSD promotion、其余65个为CPU primary；
`external_ready`的648 blocks只是lookup正命中，不能当成真实GPU恢复。当前
movement amplification确实偏高，但不能仅凭aggregate删除某批store。

对架构候选的离线反事实进一步给出No-Go证据：CPU压力≥0.8时，当前64-block首轮frontier中
第16块之后共有1151个唯一接纳块；这些块后续有240个access、131个reuse、144个SSD backing，
并贡献48/129=37.2%的实际SSD load。候选若把首owner base从64缩为16，第二owner会按factor 4
重新扩到64；现有aggregate没有canonical-owner时序，无法判断这48个load会丢失、延迟还是
被重新接纳。因此该工件不能证明缩窄安全，也不能证明必然损失，只能将候选保持No-Go等待
时序重放或受控A/B。306个backing块中有29个在窗口内没有`reuse`反馈且后续0个
被load，理论上可省约9.5% SSD写；但工件右删失且该上界太小，预计不足以带来5%端到端收益，
当前也不值得引入新的cohort策略复杂度。

因此本轮默认热数据面不再盲改。当前唯一任务收敛为：修完并独立审计fixed-throughput
measurement合同，修正文档漂移，记录上述No-Go后提交推送。若继续下一轮结构候选，必须先
书面锁定新的高压力SAVER-current/SAVER-candidate固定A/B及命中不降门槛；不能从本工件直接
宣称减准入一定提高性能。

measurement修复现已闭合：point分别发布`measurement_valid`与`slo_sustainable`；fixed
diagnostic只在前者失败时停止，合法SLO饱和会继续后续attempt/rate/mode。full-window的
request/input/output/total-token throughput及request goodput必须完整、有限、非负；
声明steady-state后同样要求完整。非法raw同时令正式`passed`和
`performance_claim_eligible`为false，不能进入goodput边界；fixed聚合再做独立校验。
缺失、NaN、Inf、负数和正式point反例均已覆盖。最终相关文件49项、当前
`tests/test_saver`全量134项、module boundaries、repository hygiene、compileall和
`git diff --check`通过；tester与auditor均为`NO-BLOCK`。没有为该runner修复重跑云端
Qwen3-4B点，因为已有同commit/trace/config原始点且数据面未变。

## 1.12 2026-07-27 frontier固定A/B书面Go

用户继续要求全面修复和性能提高。reader与architect确认：现有3 RPS事件缺少候选执行后的
逐content owner生命周期、CPU residency和重算/再接纳动态，补静态counterfactual不能精确
预测物理SSD命中；本轮不为此增加复杂遥测或离线模拟器。

下一步改为用现有CLI做一次真实固定A/B，不修改热代码或默认值。两个点均绑定clean
`0e25171c4805ec93cae588f6c4f40a6c18206c87`、同一Qwen3-4B snapshot、同一已物化
4096-token/80-request trace SHA
`a006e90fe538e5830ad3b2f564164c8b4388373365b9abfc2ef5952a03b1f582`、同一
`302689.10340964794 us / 4096 tokens`重算标尺、3.5 RPS、CPU 0.25 GiB、SSD 4 GiB、
MLT off及全部arrival/SLO/resource合同：

1. current先运行：省略显式probation，effective为1024 tokens/64 blocks；
2. current测量有效后才运行candidate：显式
   `--saver-store-probation-tokens 256`，即16 blocks；factor 4保持，owner frontier为
   `16→64→256…`；
3. 每点一次、分离output root、不重跑2/3 RPS、不运行native、其他rate、搜索、8192、容量、
   seed、顺序平衡、矩阵或消融。

显式256是所有压力下的强筛选probe，不等于“仅高CPU压力缩窄”。current任一arrival、身份、
输出、资源、commit/dirty或物理门禁失败立即停止，不运行candidate；candidate相同门禁失败
立即停止并No-Go。candidate external-hit tokens或SSD→GPU complete tokens低于current即
No-Go；命中不降时，还必须raw/steady throughput至少提高5%或SLO-goodput有实质改善，且
GPU→CPU/SSD写量或movement amplification同步下降，才进入新的热路径设计。单次固定A/B
不能产生正式可持续边界。

## 1.13 frontier固定A/B结果与No-Go

两个点均在detached clean worktree`/root/proj21-frontier-0e25171`完成一次；云端未知修改的
`/root/autodl-tmp/proj21`保持不动。除output root、port及candidate显式
`saver_store_probation_tokens=256`外，`competition_metrics.json.config`逐字段一致。
两点均为80/80完成、0失败、0右删失，`measurement_valid=true`、
`slo_sustainable=true`、SLO fraction 1.0；commit/dirty、trace SHA、arrival、
request/response identity、输出完整性、资源和真实SSD物理复用门禁均通过。
两点80项`request_output_sha256`完全一致，20组数值路径配对无差异；但工件明确把
same-boundary correctness标为本diagnostic不要求且不可用，因此这里只能证明本点输出
完整性，不能替代既有same-boundary payload资格。

| 指标 | current 1024 tokens | candidate 256 tokens | candidate变化 |
|---|---:|---:|---:|
| raw request throughput/goodput | 3.461077 RPS | 3.458252 RPS | -0.0816% |
| steady request throughput/goodput | 3.559156 RPS | 3.556519 RPS | -0.0741% |
| TTFT mean / p95 / p99 | 360.843 / 624.823 / 747.812 ms | 349.935 / 595.521 / 678.268 ms | -3.02% / -4.69% / -9.30% |
| external-hit / SSD→GPU complete tokens | 1040 / 1040 | 1296 / 1296 | +24.62% |
| GPU→CPU save bytes | 6,339,428,352 | 5,131,468,800 | -19.05% |
| SSD write bytes | 568,590,336 | 530,841,600 | -6.64% |
| 总物理移动 | 7,365,722,112 | 6,044,516,352 | -17.94% |
| movement amplification | 48.0308× | 31.6296× | -34.15% |
| CPU core-seconds/request | 0.234000 | 0.225250 | -3.74% |

`ssd_gpu_load_completed_blocks`是成功完成次数，current/candidate分别为65/81；
`observed_window_tier_chain.ssd_to_gpu_completed_keys`是按时间链求交后的不同物理key集合，
分别为64/48。同一key可为后续请求重复完成恢复，因此两者不是同一口径，不能用集合去重数
否定完成token，也不构成账本不一致。candidate恢复次数增加但唯一key覆盖减少，说明收益
更集中于少量热key；由于当前仍没有逐请求物理token归属，不把它扩写为命中率或有效上下文
正式结论。

工件：

- current root：
  `/root/autodl-tmp/proj21-frontier-fixed-0e25171-current-r3p5/`；
  point/competition SHA256分别为
  `4d2cb9ec4e12c93bd45c1f9a47839909256bda67caba97f5c46b31e7ddb80296`、
  `09ad96f43d533e344b185fb973f4155cd1ebda84aef956487ab5cfd9d4706cac`；
- candidate root：
  `/root/autodl-tmp/proj21-frontier-fixed-0e25171-prob256-r3p5/`；
  point/competition SHA256分别为
  `0eb7bb9a1b9c4808d9b9c7807acd9b883d5b1ccfddad664e999094c180536bb5`、
  `92b295409487cd5efc421e04736cb3eb351e135168d91f49ed3ccd1fafef782d`。

candidate虽然改善尾延迟、真实恢复和移动效率，但raw/steady吞吐均微降，且两点
SLO-goodput相同，没有满足§1.12预锁定的“吞吐至少提高5%或SLO-goodput实质改善”条件。
因此该全压力256-token默认值候选判定`No-Go`，不进入热代码实现、不改默认值，也不追加
rate、seed或搜索来追逐结论。该结果仍是单次开发期diagnostic，`performance_claim_eligible`
为false，不能冒充正式可持续边界。

## 1.14 8 RPS饱和固定A/B书面Go

用户在压力条件化路线审计后明确要求继续。只读源码与既有2/3 RPS原始事件证明，
`cpu_pressure>=0.8`在CPU 0.25 GiB几何中主要表示cache已填满，而非服务已接近吞吐饱和：
store callback中分别有117/120和124/127处于高压，只有开头三次为
`0、0.566、0.566`。因此暂不为“约97.5%回调仍等价于全局256”的条件分支增加热路径状态。

本Go只解冻一个8.0 RPS固定A/B，用现有全局probation参数先回答“frontier缩窄在真正压力区
能否转化为吞吐收益”。8 RPS由3.5 RPS current的GPU SM均值40.09%线性外推到约90%得到
`3.5*0.90/0.4009≈7.86`后预锁定；它不是搜索结果。执行合同：

1. 在同一新detached clean commit、同一Qwen3-4B snapshot、80-request/4096-token trace
   SHA`a006e90fe538e5830ad3b2f564164c8b4388373365b9abfc2ef5952a03b1f582`、
   同一资源、arrival、SLO、MLT off及
   `302689.10340964794 us / 4096 tokens`标尺下，current默认1024先运行一次；
2. current只有在commit/dirty、trace、arrival、身份/输出、资源、raw测量和真实物理复用
   门禁全部通过时，才允许运行显式256 candidate一次；current允许SLO不持续，因为本点
   正在观测饱和，但`measurement_valid`必须为true；
3. current若GPU仍明显未进入压力区且SLO fraction仍为1.0，本点判无信息并停止，不运行
   candidate；不得改为7/7.5/更高rate补跑；
4. candidate命中或SSD→GPU complete tokens下降、movement未降低至少10%、或raw/steady
   throughput与SLO-goodput均未提高至少5%，整条frontier缩窄吞吐路线`No-Go`；
5. 不修改默认值，不实现压力条件化，不运行其他rate、retry、native、seed、8192、容量、
   正式goodput搜索、完整消融、顺序平衡或最终矩阵。

只有全局256在该点同时满足真实性、吞吐/goodput、命中和movement门槛，才允许重新评估：
直接采用更简单的全局256，或在出现明确低占用warm-set损失时实现request/content锁存的
占用条件化候选。单次8 RPS仍是开发期diagnostic，不能声称正式最大可持续goodput。

## 1.15 8 RPS固定A/B结果与frontier路线No-Go

两个点均在detached clean`9b1b9bd77252310c679ed153130934d4cba3591c`、同一trace、资源、
arrival、SLO和重算标尺下各完成一次；配置除output root、port及candidate显式probation=256
外逐字段一致。两点均80/80完成、0失败/请求右删失，`measurement_valid=true`，commit/dirty、
trace/arrival、request/response、80项输出SHA、20组数值路径、资源及真实CPU→GPU物理复用
门禁通过。两点均因SLO不持续而`passed=false`，这是本饱和诊断的有效观测，不是测量失败；
same-boundary在本diagnostic仍为`required=false/available=false`，不新增payload正确性claim。

| 指标 | current 1024 | candidate 256 | candidate变化 |
|---|---:|---:|---:|
| raw throughput | 7.462074 RPS | 7.359432 RPS | -1.38% |
| steady throughput | 7.656067 RPS | 7.546469 RPS | -1.43% |
| raw SLO-goodput | 4.570520 RPS | 3.955695 RPS | -13.45% |
| steady SLO-goodput | 4.651787 RPS | 4.012047 RPS | -13.75% |
| SLO fraction | 61.25% | 53.75% | -7.50百分点 |
| TTFT mean / p95 / p99 | 874.064 / 1403.579 / 1536.988 ms | 965.607 / 1647.784 / 1689.682 ms | +10.47% / +17.40% / +9.93% |
| external-hit tokens | 128 | 528 | +312.50% |
| SSD→GPU complete tokens | 0 | 16 | +16 tokens |
| GPU→CPU save bytes | 3,715,891,200 | 3,100,114,944 | -16.57% |
| SSD write bytes | 301,989,888 | 377,487,360 | +25.00% |
| 总物理移动 | 4,102,815,744 | 3,595,567,104 | -12.36% |
| movement amplification | 217.375× | 46.1818× | -78.75% |

current的128 external tokens对应1个真实CPU→GPU完成事件、8个load blocks，但
`reuse_tier=cpu_or_ssd_unattributed`且SSD→GPU complete为0，不能细分其物理来源；这仍不是
catalog计数。其SSD demote/load已发生，但15个terminal promotion中11个在GPU恢复前因
`resource_wait_cost_unavailable`回退。candidate完成1 block/16 tokens的明确SSD→GPU恢复；
其余512 external tokens没有SSD→GPU完成归属，不能宣称来自CPU或SSD。

候选的负收益集中在状态变化后：cold/learn平均TTFT分别只回退2.52%/1.66%，shift/adapt却
回退21.16%/14.84%。同时SSD written keys从128增至160，观测窗内later-loaded keys从27降至
16，backing utility从21.09%降至10%。这些观测与状态切换后可复用覆盖变窄、SSD写效用
下降的解释一致；但utility在工作负载结束时右删失，且没有逐请求/逐phase物理来源或重算
token归因，不能把覆盖损失、CPU命中来源、重算或迁移等待写成已测机制。

预锁定条件要求命中不降、movement至少下降10%，并且吞吐或SLO-goodput至少提高5%。
candidate只满足前两项，核心吞吐与goodput反而下降，故全局frontier缩窄路线严格
`No-Go`。不改默认1024，不实现占用条件化，不尝试其他rate/seed或新阈值；继续冻结正式
goodput、容量、8192、顺序平衡、完整消融和最终矩阵。

工件：

- current root`/root/autodl-tmp/proj21-frontier8-fixed-9b1b9bd-current-r8/`，
  point/competition SHA256：
  `47d6a816e90810eaff92722e09d70478d56dabe3d4618ba58909a3a8eff8a2f2`/
  `de730af05c247d29e4ef03f04642e0c63fedb4ea68a4a9d2e2f7aeba8359d686`；
- candidate root`/root/autodl-tmp/proj21-frontier8-fixed-9b1b9bd-prob256-r8/`，
  point/competition SHA256：
  `d6ec8c2e8cd786475cf31f6c702488df5e01efb923fcd1f4df52e690a42a883b`/
  `89c0ea816d38244bdd54e95235fd2edfa271366874863fdb98f010e1cff68504`。

## 1.16 2026-07-28 在线策略执行数据面shadow书面Go

用户确认现有在线学习仍是唯一驱逐、加载、准入和预取决策者；本轮不修改
`PolicySignals -> SAVERDecision`、FTRL/Ghost学习、frontier或策略默认值。当前唯一任务是
先补齐从已接纳load到真实GPU完成的逐request/key物理执行漏斗，再用一个既有8 RPS固定点
判断执行数据面是否存在至少5%的端点优化上界。

本Go只解冻：

1. 在现有promotion plan、shared flight和SSD job上增加不改变行为的时间、consumer、
   detach、staged/commit和GPU完成归属；
2. consumer输出`promotion_execution_funnel.v1`，严格按
   `run + request + job + key + generation`对账
   `plan -> flight -> SSD validated -> CPU committed -> GPU prepared -> GPU completed`；
3. 本地聚焦测试、tester与auditor闭合后，提交并在新detached clean worktree运行一次
   Qwen3-4B、80请求、4096 token、8 RPS、CPU 0.25 GiB、SSD 4 GiB、MLT off的shadow；
4. 分别计算zero-increment shared join、late CPU binding、producer supersession和
   completion queue的保守非重叠上界。只有最大值不低于steady窗口的5%，才允许实现其中
   唯一一个候选；差距小于1个百分点时按
   `completion queue -> shared join -> producer supersession -> late bind`选择。

aggregate external hit不进入SSD物理命中分子；只有同request/key的严格
`ssd load -> CPU publish -> GPU prepare -> GPU complete`链可采信。`prepare_store`只表示
producer尝试，只有`complete_store(success=True)`可作为CPU producer覆盖证据；当前公开接口
没有异步per-key APC ready通知，本轮不以APC aggregate或请求结束推断可取消key。

shadow任一身份、arrival、输出、资源、事件顺序、引用/预算收敛或工件合同失败立即停止。
四条路线均低于5%时直接`No-Go`，不实现微优化、不增加rate/seed/阈值。正式goodput、容量
搜索、8192、完整消融、顺序平衡、多seed和最终矩阵继续冻结。候选若被解冻，固定A/B仍须
同commit、同trace和同资源，且steady吞吐至少提高5%或SLO-goodput提高10%、SSD到GPU因果
tokens不降，才可进入一次既有6x4096资格复核。

本地shadow骨架已实现但尚未产生性能结论：

- 正式`summary`路径不采集新增阶段时钟、poll计时、source map或producer扫描；本轮字段只
  在显式`--saver-promotion-shadow`强制的`diagnostic`模式启用；
- GPU tokens只接受active consumer沿同`job/generation/key`通过
  `submitted -> SSD validated -> CPU published -> GPU prepared -> GPU completed`的严格
  递增链；坏key、伪request、重复prepare/complete及aggregate external hit均不能贡献；
- shared上界只计source CPU publish之后仍残留的调度延迟；late bind只接受
  `cpu_reserve_limit/cpu_allocation_unavailable`；producer按真实consumer归属且partial
  flight不计；completion queue只计job snapshot与`future.done()`扫描；
- request路线分子只覆盖replay steady request IDs；completion queue使用tier
  `init -> shutdown`自身观测窗口，不再把全run分子除以steady分母；
- runner硬绑定权威trace SHA
  `a006e90fe538e5830ad3b2f564164c8b4388373365b9abfc2ef5952a03b1f582`及既有
  8 RPS资源合同。停服不clean立即失败；未证明进程组消失时保留SSD工件，禁止边运行边删除。

本地最终聚焦复核为92项通过（manager 22、SSD 17、metrics/runner 53）；模块边界、仓库
卫生、相关`compileall`和`git diff --check`通过。仓库当前共146项测试，仍低于200上限。
这些只证明shadow consumer和fail-closed合同闭合，不证明吞吐、有效上下文或命中率提高。
最终独立auditor复审无阻断，允许提交、推送并执行唯一一次锁定8 RPS shadow。

唯一一次云端shadow已经执行并按门禁停止：

- 本地实现、92项聚焦回归和独立审计已提交、推送为
  `96e392822dba93737b613e9e391dd5998d6f828e`；云端detached clean worktree为
  `/root/proj21-shadow-96e3928`，原`/root/autodl-tmp/proj21`脏树未触碰。
- Qwen3-4B、80请求、4096 tokens、8 RPS point绑定trace SHA
  `a006e90fe538e5830ad3b2f564164c8b4388373365b9abfc2ef5952a03b1f582`。commit/dirty、
  exact arrival、request/response ID、80/80完成、输出完整性和资源窗口均通过。
- 逐key漏斗观测到2个physical flights、2个SSD validation、2个CPU commit及1个GPU
  prepare/complete；严格因果覆盖56 keys、896 tokens，并明确排除aggregate
  `external_hit_tokens=1040`。
- scheduler/worker JSONL缺少`ssd_completion_poll_summary`，completion observation
  window因而无效，`completion_queue` headroom不可解析。结果严格为`decision=invalid`、
  `measurement_valid=false`，实验立即停止；没有重跑、没有选择或实现候选，也没有吞吐、
  goodput、命中率或性能提升claim。
- summary当前只由`SSDTier.shutdown()`发出；server log显示vLLM收到SIGTERM后采用
  abort/0s并内部force-kill一个remaining process，另有一个`resource_tracker` semaphore
  warning。该时序与tier teardown/metrics flush未完成一致，但独立审计完成前只记为高可信
  根因，不写成已证明的SAVER泄漏。
- runner-owned process group已消失，已知mmap和point SSD payload已清理；这些证据不等于
  OS级绝对零残留。工件root为`/root/autodl-tmp/proj21-shadow-96e3928-r8/`；point、
  cleanup、scheduler metrics和server log SHA256分别为
  `5a4abc9970b2ed17cfc736060ded811f74c8be10b66788a862dfaadead802519`、
  `e6f1a2b6a3be50c4c903b7764973063b2621e1c6662821ff41dac124f816579c`、
  `9508fb817e43480bf04cc0f050eb727819ece4e3a86df9f3ba31dbd6dcc488d4`和
  `bbd16e458f01707c611706d946510daba72fe4f1de62436a849abc334aced426`。

用户随后要求暂停。恢复后的唯一任务是局部修复diagnostic completion-poll累计摘要的
生命周期可见性，使它在外部停服前产生可审计快照且不污染summary/正式热路径；补最小
正反例并独立审计。没有新的书面Go不得重跑shadow；不得把缺失摘要当0、放宽门禁、启动
候选A/B、正式goodput、容量、8192、seed、完整消融或最终矩阵。

## 1.17 2026-07-28 completion-poll生命周期本地修复

上一shadow缺少poll summary的根因已经在本地代码层闭合。原实现只在
`SAVERSSDSecondaryTier.shutdown()`最后写一次`ssd_completion_poll_summary`；外部SIGTERM
触发vLLM abort/force-kill时，EngineCore可能未执行到tier shutdown和metrics flush。新实现
没有改变SSD I/O、promotion、manager或在线策略行为：

- 仅在`metrics_mode=diagnostic`时，`get_finished_jobs()`累计完成后于首次poll、距上次至少
  250 ms或本轮回收terminal job时写同步flush的累计
  `ssd_completion_poll_snapshot`；summary/off不采集新增poll时钟，也不发新事件；
- snapshot与shutdown final summary共享tier-local `source_id`和严格递增`snapshot_seq`，
  记录tier init到snapshot的单调时钟窗口、calls、examined/completed jobs和poll CPU；
  metrics写出在SSD主锁外，并由独立emit lock保持序列和文件追加顺序；
- consumer不再把多个累计快照求和，而是对唯一source验证序号、窗口和全部累计字段后只取
  最新值。只有非final snapshot、final summary缺失时仍可形成合法观测；final紧随terminal
  snapshot时允许累计counter相等；
- 缺失保持`None`；畸形、失败、重复、倒退、零窗口、legacy与新协议混用或多个source均
  fail-closed，completion potential和observation为`None`。当前locked shadow只有一个SSD
  tier；未来若支持多tier，必须另定义跨source窗口合同，不能在本consumer中相加猜测。

最终本地验证：

```text
python -m pytest \
  tests/test_saver/test_core_ssd.py \
  tests/test_saver/test_core_metrics_and_runner.py -q
80 passed

python -m pytest tests/test_saver --collect-only -q
156 tests collected

module boundaries、repository hygiene、相关compileall、git diff --check：passed
```

独立tester先完成受影响集合和静态检查；最终auditor实际重放并推动闭合三项阻断：
shutdown terminal snapshot与final同counter的误拒绝、双source各3%被错误合成为6%候选，
以及缺少“仅有停服前snapshot、没有final”的精确正例。最终结论为`PASS / NO-BLOCK`。

当前没有重跑云端shadow，也没有新的吞吐、goodput、有效上下文或命中率结论。当前唯一任务
恢复为冻结本地修复和既有失败工件，等待用户对“同一Qwen3-4B、同trace、同8 RPS、单次
diagnostic shadow复验”给出新的明确书面Go。获得Go后只复验一次；摘要/窗口、身份、arrival、
输出、资源或逐key物理链任一失败立即停止。通过且唯一保守上界达到5%后，才可按既有优先级
选择一个执行数据面候选。正式goodput、容量、8192、seed、顺序平衡、完整消融和最终矩阵
继续冻结。

2026-07-28用户随后以“下一步”明确授权执行上述唯一单次复验。本Go只解冻：推送本地
生命周期修复，在新detached clean worktree记录环境，并按相同Qwen3-4B、trace SHA、
80请求、4096 tokens、8 RPS、CPU 0.25 GiB、SSD 4 GiB、MLT off配置运行一次diagnostic
shadow。禁止自动重试、换rate、增加seed或进入正式实验；任一门禁失败立即停止并保留工件。

## 1.18 2026-07-28 completion-poll shadow复验与结构路线No-Go

上述唯一一次复验已经完成，没有重试或扩大范围。代码与Go检查点为
`7a468c4e6caca11e5c1f0aff6b2de917f388ee8c`；云端使用detached clean worktree
`/root/proj21-poll-shadow-7a468c4`，未知修改的`/root/autodl-tmp/proj21`没有触碰。运行前
9项poll相关最小回归、module boundaries、repository hygiene及diff-check通过。Qwen3-4B
snapshot、80-request/4096-token trace SHA
`a006e90fe538e5830ad3b2f564164c8b4388373365b9abfc2ef5952a03b1f582`、8 RPS、
CPU 0.25 GiB、SSD 4 GiB、MLT off、重算标尺和其余锁定资源合同与上一点一致。

本次结果严格为有效diagnostic、结构候选`No-Go`：

- commit/dirty、模型、trace、request/response ID、80/80完成、0失败、输出完整性、exact
  arrival及资源窗口通过；arrival dispatch p99为2.220 ms，远低于5 ms门槛；
- 唯一SSD tier在外部停服前写出39个累计snapshot，source唯一、seq 1..39连续，最新累计
  为98次poll、33次job检查、17次完成、298.591 us poll CPU和
  12,337,142.705 us观测窗口。final summary仍因上游abort/0s停服缺失，但snapshot-only
  合同有效，consumer只取最新累计值，没有重复求和；
- `promotion_execution_funnel.v1`有效并排除aggregate external hit。阶段为
  4 plans -> 3 flights -> 3 SSD validated -> 3 CPU committed -> 0 GPU prepared/
  completed；本点没有可归属SSD→GPU正命中，因此不得宣称SSD命中收益。另有worker记录的
  128 tokens真实CPU→GPU完成，但其来源为`cpu_or_ssd_unattributed`，没有进入SSD因果分子；
- 原point consumer正确给出completion queue
  `298.591 / 12,337,142.705 = 0.0000242026`，即约0.00242%，shared join和producer
  supersession均为0；但它用exact字符串比较steady trace ID与vLLM的
  `cmpl-{request_id}-0-{8hex}` envelope，错误地把7个late CPU binding事件静默过滤为0。
  修复后复用权威bounded-ID resolver，对同一不可变raw离线重消费得到late潜力
  77,485.98 us、`maximum_headroom_fraction=0.007512028216214339`（0.7512%），并记录
  `request_id_resolution.late_cpu_binding.cmpl_envelope=7`。原point SHA仍绑定有缺陷的
  自动consumer输出，纠正值绑定本文所在修复；四条路线的纠正最大上界仍远低于预锁定5%，因此
  `measurement_valid=true`、`decision=no_go`和`selected_route=null`方向不变；
- 本点SLO成功率仅0.60，raw/steady吞吐为7.4647/7.6588 RPS，因此整体
  `passed=false`、`diagnostic_only=true`、`performance_claim_eligible=false`。这些数值
  只证明点具有压力和shadow可测，不能作正式goodput或性能提升claim。

runner-owned process group已消失，已知mmap和point SSD payload已删除，clean worktree无
修改且没有活动vLLM/SAVER进程。vLLM日志仍记录内部force-kill一个remaining process和一个
`resource_tracker` semaphore warning；按原生Linux合同只记cleanup caveat，不能声称
OS级绝对零残留，也不能据此归因为SAVER泄漏。

工件root为`/root/autodl-tmp/proj21-poll-shadow-7a468c4-r8/`。关键SHA256：point
`4bceccff3e653ab32f2dd5d5d97feedb01829da8f91ef77a9c48c4cbe7e31a60`；
competition metrics
`3756c659d8be713089cde3885af5c74a222310faaedef8d9061531b190dd010a`；
scheduler/worker metrics分别为
`0bf14c0ae43c7c3caf9348ef795c06ed2ebd3110d5876aa5cbb83012fb68abf0`和
`690f7aaacc98e15fbc876b230ec813bd02414f5eec0b720ebc294a59f3a0cd35`；
server log
`a113c578dc9c821495317096f73136742fff0deb57bd260a3a540a1611695830`。

completion-poll生命周期修复已经取得原生正例。随后发现并修复shadow consumer的bounded
request-ID归属缺陷；对不可变工件离线重消费即可纠正，不重跑云端。纠正后预锁定四条执行
数据面路线仍全部低于5%；不得重跑本点、增加rate/seed、实现completion queue或其他三个
候选。consumer纠正的promotion-shadow聚焦为10 passed，完整受影响runner文件为71 passed，
当前核心集合165项且仍低于200上限；module boundaries、repository hygiene、相关
compileall和diff-check通过，独立tester结论为PASS。当前唯一任务是在最终auditor复审通过
后提交该consumer纠正与文档，然后冻结本轮No-Go证据。最终auditor已独立重消费不可变工件、
复跑10项聚焦和静态门禁，结论为`PASS / NO-BLOCK`。本文提交推送后唯一任务为冻结本轮
No-Go证据并等待新的明确任务。正式goodput、容量、8192、顺序平衡、完整消融和最终矩阵
继续冻结。

## 1.19 2026-07-28 GPU/APC覆盖后的promotion及时取消候选

用户在§1.18冻结后明确要求继续执行下一条数据面结构优化，并要求不再逐次询问许可。本次
续行只解冻：只读重消费既有8 RPS工件、局部实现一个不改变在线策略的执行数据面候选、
聚焦测试与独立审计，以及通过后在新clean detached worktree运行一次同配置
diagnostic。它不解冻正式goodput、容量、8192、seed、顺序平衡、完整消融或最终矩阵。

对§1.18不可变scheduler JSONL和当前vLLM 0.23.0公开offloading scheduler的联合复核发现：

- 4个promotion plan中，3个物理flight都完成SSD校验和CPU publish；每个plan在CPU ready后
  仍存活约0.37--0.85秒，最后全部以`request_finished`释放，GPU prepared/completed为0；
- CPU publish后、request finish前只观测到非pending miss，没有任何plan prefix
  `ready=true`。vLLM只会从当次GPU-local/APC边界之后开始connector lookup；plan存活、
  未取消且planned key已经CPU ready时必返回true。因此这批请求开始运行却没有再次查询
  planned key，说明并发GPU/APC已把local prefix推进到plan之后，而SAVER仍保留CPU pin、
  owner和可能的flight consumer；
- 依照紧邻`policy_feedback/touch`的保守归属，能够提前释放的owner时间为
  `1.220137 s`，相对`2 owners × 10.314921 s`为5.9144%；按113个CPU block容量加权仅
  0.788%。这只使该路线达到owner并发候选门槛，不是端到端性能提升证据。

代码候选`56ac237`不修改FTRL/Ghost、`PolicySignals -> SAVERDecision`、SSD/codec或vLLM
源码。它只在以下全部条件成立时释放当前promotion plan：

1. runtime权威`expected_kv_groups == 1`；
2. 本scheduler step对该plan的第一个lookup就是建plan时保存的明确after-prefix key；
3. after-prefix证据只来自full scan的`terminal_key`或partial scan的cutoff/trailing key。

任意未知nonprefix、任意多KV group，以及正常的planned-prefix→terminal/cutoff查询均保持
旧路径。释放复用既有shared-flight consumer detach与last-consumer cancel；superseded状态
只在当前scheduler step有效，不写入请求级永久bypass，下一step可因GPU allocation失败或
APC变化重新扫描。新增事件`promotion_local_prefix_superseded`只记录真实触发，不计外部
命中。

独立auditor首次审计发现第一版只记录“是否见过prefix key”，使同step
unknown-nonprefix→successor仍可能误取消并给出`BLOCK`。最终实现改为在任何lookup分类或
早退前消费“是否见过任意key”，新增该精确反例后auditor复审为`PASS / NO-BLOCK`。当前
本地验证：

```text
python -m pytest tests/test_saver/test_core_manager_lifecycle.py -q
30 passed

supersession聚焦：8 passed, 22 deselected
核心集合collect-only：173 tests collected
module boundaries、repository hygiene、相关compileall、git diff --check：passed
tester：PASS
auditor：PASS / NO-BLOCK
```

当前唯一任务是提交并推送本节文档检查点，在新的detached clean worktree记录commit/dirty、
GPU/CPU/cgroup/RAM/SSD、依赖、模型/tokenizer与单KV geometry，然后只运行一次与§1.18相同
Qwen3-4B、80请求、4096 tokens、8 RPS、CPU 0.25 GiB、SSD 4 GiB、MLT off diagnostic。
成功必须转化为更少的无效plan/owner占用，并进一步体现为resource-blocked减少、更多
可归属GPU complete，或吞吐/有效上下文实质改善；仅出现superseded事件或更早释放不能冒充
性能提升。身份、arrival、输出、资源、逐key因果或引用收敛任一失败立即停止。若顶层指标
没有改善，路线立即`No-Go`，不追加rate、seed或阈值。

上述唯一云端运行已经在clean detached
worktree`/root/proj21-apc-d9a33b1`、`d9a33b18a9715a398472edd4bf1acd10152c0eb7`执行。
模型、tokenizer、trace SHA
`a006e90fe538e5830ad3b2f564164c8b4388373365b9abfc2ef5952a03b1f582`、80/80请求、
request/response、输出、arrival和资源窗口通过；但主Agent重建命令时漏传了决定shadow
合同的`--saver-promotion-shadow`。`command.json`直接证明：

- runner虽有通用`--diagnostic`，但没有`--saver-promotion-shadow`；
- server extra config为`metrics_mode=summary`，而§1.18有效shadow为
  `metrics_mode=diagnostic`；
- `promotion_shadow.required=false/decision=not_requested`，所以顶层通用
  `measurement_valid=true`不能替代本节要求的execution-funnel门禁；
- 聚合器虽返回funnel对象，但因逐flight字段和poll snapshot按设计未采集而
  `valid=false`，invalid reasons为四类malformed
  `promotion_job_completed/promotion_waiter_joined/promotion_flight_completed/
  ssd_load_complete`。

这属于调用参数遗漏，不是runner或热路径回归：当前runner只在显式shadow开关下设置
diagnostic metrics、强制锁定合同并要求funnel；通用`--diagnostic`还服务其他开发期点，
不能安全等价为promotion shadow。因此不增加新的防御性CLI分支，也不修改runner。独立
auditor复核CLI、配置传播、停服采集和summary反例测试后结论为`PASS / NO-BLOCK`。

summary raw只保留了4个plan、3个SSD load、4个job complete、3个flight complete和1个
`promotion_local_prefix_superseded`。该事件对应`trace-00023`，最终release原因为
`local_gpu_prefix_superseded`；其他3个plan仍以`request_finished`释放。表面指标相对
§1.18旧点为raw/steady吞吐约-0.06%、raw/steady SLO-goodput约+2.0%、TTFT约改善1%--1.4%、
CPU core-seconds约下降4%，external-hit tokens仍为128且可归属SSD→GPU complete仍为0。
这些变化均低于5%且缺少本节权威funnel，必须只作非配对观察，不能宣称候选收益或性能
回归。

本次运行按停止条件冻结为`invalid/no-claim`，不重跑、不换rate/seed/阈值，也不进入正式
goodput、容量、8192、顺序平衡、完整消融或最终矩阵。`56ac237`只保留为已测试、已审计但
尚未取得原生性能资格的隔离候选；当前唯一任务恢复为冻结工件和本次调用错误，等待下一条
明确的数据层任务，不能把该通用diagnostic冒充同配置shadow或补跑消除错误。

权威工件root为
`/root/autodl-tmp/proj21-apc-supersession-d9a33b1-r8/`。SHA256：point
`a63c38ea08e3052677f6be4adc0ba1150a9a4f7644ae021b82243afaf1633c2d`；
competition metrics
`35463b5869fb809dffd4879a1da434c751690172a50def6c37eeeb7755ca3413`；
command
`6274c2e2eaa1224f3cef1a7e4112a7e96397d15b62407f002701495bf718603d`；
scheduler metrics
`a3cb424425aa02e05e96e8a0a20e46259644da1862f05036e3676a6f90b8d914`。runner进程组
已消失，point SSD payload和已知shared mmap均已删除，clean worktree无修改；server log
仍有vLLM内部force-kill一个remaining process和一个`resource_tracker` semaphore warning，
只记录cleanup caveat，不据此声称OS级绝对零残留或SAVER泄漏。

用户随后明确要求“继续测试”，构成对上述调用错误的一次性补跑书面Go。该Go只允许在新的
clean detached worktree补上`--saver-promotion-shadow`，以§1.18锁定的同一Qwen3-4B、
trace SHA、80请求、4096/1 tokens、8 RPS、CPU 0.25 GiB、SSD 4 GiB、MLT off、
adaptive/deferred、promotion owner 2和同一recompute标尺运行一次。执行前必须由独立
tester对完整CLI合同给出PASS；本次若仍有shadow required、diagnostic metrics、funnel、
身份、arrival、输出、资源、逐key因果或引用收敛失败，立即停止且不得第三次重跑。正式
goodput、容量、8192、seed、顺序平衡、完整消融和最终矩阵继续冻结。

该补跑已在clean detached worktree`/root/proj21-apc-shadow-9d3dd59`、
`9d3dd5987a070cbc5939adf39f88477ebb97d546`完成。tester先只读复核完整CLI为PASS；实际
`command.json`确认同时存在`--diagnostic`和`--saver-promotion-shadow`，server为
`metrics_mode=diagnostic`。80/80完成、0失败/右删失，commit/dirty、Qwen3-4B
模型/tokenizer、trace SHA、request/response、输出、arrival和资源窗口通过；最大dispatch
lag为1.758 ms。专用shadow为`required=true/passed=true/decision=no_go`，funnel
`valid=true`且没有invalid reason：

- 4 plans -> 3 physical flights -> 3 SSD validated -> 3 CPU committed ->
  0 GPU prepared/completed，可归属SSD→GPU token仍为0；
- 40个completion-poll snapshots来自唯一source，97次poll、31次job检查、17次完成，
  completion-queue上界约0.0020%；
- late CPU binding保守上界为0.7511%，shared join和producer supersession均为0，四路线
  最大值仍远低于预锁定5%；
- `trace-00023`触发唯一一次`promotion_local_prefix_superseded`。其plan从reserve到release
  的权威`plan_elapsed`约0.445秒，旧有效点同请求约0.914秒，局部缩短约0.469秒；其他3个plan仍以
  `request_finished`释放。该局部释放没有改变plan/flight/CPU commit数量、7个late
  allocation事件或GPU完成。

与§1.18旧有效点相比，候选raw/steady吞吐
`7.464736/7.658808 -> 7.460283/7.653805 RPS`，分别下降0.060%/0.065%；raw/steady
SLO-goodput分别下降0.060%/0.065%，SLO fraction同为0.60。TTFT mean/p50/p95/p99分别回退
1.66%/4.15%/2.05%/1.97%；CPU core-seconds增加0.93%，external-hit tokens同为128，
可归属SSD→GPU token同为0。这是单次开发期diagnostic，不是正式goodput；但它足以回答本
候选是否达到预锁定的结构收益门槛。

因此`56ac237`的local-prefix supersession路线严格`No-Go`：机制真实触发且局部释放正确，
但没有转化为吞吐、有效上下文、物理命中、resource-blocked或资源收益。不得追加第三次
运行、rate/seed/阈值或继续微调该路线；代码保持可回溯候选，不据此宣称性能提升。当前唯一
任务恢复为冻结有效No-Go工件，等待新的结构性数据层方向；正式goodput、容量、8192、
顺序平衡、完整消融和最终矩阵继续冻结。独立tester工件复核为PASS，最终auditor为
`PASS / NO-BLOCK`。

权威工件root：
`/root/autodl-tmp/proj21-apc-shadow-9d3dd59-r8/`。point/competition/command/scheduler
SHA256分别为
`80dbca475820f6aa2f716dd618f17f407e3b92fad1b59213f4fe8306e0917a31`、
`09b4a599c9aa107cc319409773538cf9bb896a79ac82f002eff73f088c499245`、
`2074966971df4608ced8160ca67b33a137571958edfd974bb2fb04220d085771`、
`632d498ae9f954ff6c470774650439fb9de3a7a6886a4fef3185cb133d7fc1b1`。
runner-owned shutdown为clean、未升级SIGKILL且进程组消失；point SSD payload和登记mmap
均已删除，worktree clean且无活动GPU计算进程。server log仍出现vLLM内部force-kill一个
remaining process及一个`resource_tracker` semaphore warning，只作为cleanup caveat，
不能据此声称OS级绝对零残留或SAVER泄漏。

## 1.20 2026-07-28 ljx在线策略合并与真实诊断Go

用户明确要求详细审计队友策略改动、合并到`gzy`并与当前数据层做真实测试。远端只读盘点
没有`ljx-legacy` ref；同日唯一最新策略分支为
`origin/ljx-policy=732ab7f449c0ffb8c777145562a7dbd8af39c64d`，提交说明与用户描述相符。
该分支从`96e3928`分出一个策略提交，当前`gzy=08a92d0`从同一基线包含11个数据层/诊断
提交，因此本节书面Go只解冻：

1. 审计并合并`origin/ljx-policy`，不改SSD/codec/manager状态机；
2. 修复审计发现的局部策略语义缺口，做不超过200项测试约束内的聚焦及一次汇总验证；
3. 提交推送后，从确切合并commit建立clean detached worktree；
4. 用既有Qwen3-4B、480×4096、1 RPS低压力v3 trace运行一次online/LRU
   connectivity诊断，两侧共享同一次native/no-APC实测recompute profile。

审计确认策略分支没有越过`PolicySignals -> SAVERDecision`边界，也没有修改payload、
索引、ref、promotion或vLLM源码。合并前已发现并修复四项问题：

- ghost年龄由真实scheduler step而不是engine access counter起算，且只在物理eviction
  成功后记录；
- 衰减为0的ghost不再完整惩罚全局动作权重，部分反馈按0..1强度缩放；
- SSD pending/max信号缺失时端到端保持`None`，backing按不可用处理；load不受写预算抑制；
- 成本、confidence、衰减参数和outcome统计随`policy_decision.metadata`进入真实遥测。

合同同时明确低样本保守先验、store按物理key而load按原子job的结果单位，以及key历史绑定
content hash + KV group。当前合并态的learning/runner与executor/policy两文件共43项通过，
最终核心集合199项全部通过；相关compileall和diff-check通过。独立tester为PASS，
最终auditor为`PASS / NO-BLOCK`；提交推送和云端点仍待完成，因此当前不得声称策略收益。

队友handoff记录的云端树`af97e2b`没有推送且当前仓库缺少该commit object，无法证明其tree
等于`732ab7f`。相应167项测试、480×4096工件和online恢复token比LRU少9.01%的No-Go只保留
为历史诊断，不能替代本节确切合并commit的验证。

当前唯一任务：完成本地汇总门禁和独立复核，提交推送后只运行上述一次真实策略配对并审计
物理分叉。任一commit/dirty、trace SHA、tokenizer、arrival、request/response、输出、
资源、LRU零学习、成本profile或逐key物理归属失败立即停止；没有可解释物理分叉也立即
停止。该点没有权威per-request same-boundary payload oracle，始终是development
connectivity而非正式性能claim。不得自动重试、调参、增加rate/seed、做顺序平衡、8192、
正式goodput、容量搜索、完整消融或最终矩阵。

## 1.21 2026-07-28 ljx合并提交的原生策略配对No-Go

`origin/ljx-policy=732ab7f`已由merge commit
`6e23d966e06875aad7009a76e4e6c59862a8189a`合入并推送`gzy`。系统中断后发现四个
zero-length loose Git object；其SHA和当前tree对应文件逐一匹配后用`git hash-object -w`
从工作树重建，原空对象移到`/tmp/proj21-git-object-repair.CdtsYI/`作可恢复备份。
恢复后的`git fsck --full --no-reflogs`没有missing/corrupt，只报告历史dangling对象；
`HEAD=origin/gzy=6e23d96`且工作树干净。该故障没有改变commit tree或实验代码。

云端从该提交建立clean detached worktree`/root/proj21-policy-6e23d96`，未覆盖仍在
`5a1727a`且含未知修改的`/root/autodl-tmp/proj21`。云端43项聚焦测试通过；随后只按§1.20
运行一次锁定的development connectivity：

- 工件：`/root/autodl-tmp/proj21-policy-pair-6e23d96-r1/`，总清单校验通过；
  `competition_metrics.json` SHA256为
  `ab2484c17c0f38dc7ee01095bbee8da8906fe1de16af39fcface40476d48fe6d`；
- Qwen3-4B snapshot、真实tokenizer、480个4096-token请求、固定1 RPS、seed 42、CPU
  0.25 GiB、SSD 4 GiB、MLT off；两侧共享同一个native/no-APC实测recompute profile：
  4096 tokens中位数`308708.131313324 us`；
- 两侧均为commit`6e23d96`、dirty false，trace SHA
  `30295e863a41ee63014524fcbd58296346f1fb5eed7da11e31636b7f79d60b45`，
  480/480完成、0失败、0删失、输入/输出长度与request/response identity门禁通过；
  arrival replay通过，online/LRU最大dispatch lag分别为2.395/2.871 ms，资源采样有效；
- online产生296次FTRL、296次ghost和296次策略权重更新；LRU三项均为0，零学习门禁通过；
- online的CPU→GPU总恢复为111 blocks/1776 tokens，其中SSD→GPU子集为104 keys/
  1664 tokens、CPU-primary为7 blocks/112 tokens；LRU总恢复与SSD子集均为
  111/1776，CPU-primary为0。SSD子集差异恰为
  `trace-00111`的七个连续物理key，归属`rag:learn:recall:doc-a`/
  `recall_probe`。七个key均已在online物理store，但当次没有load/GPU complete；LRU则完成
  完整链。因此这是可解释的真实物理分叉，不是权重或aggregate counter伪分叉；
- 但两侧`promotion_execution_funnel.valid=false`，共同原因为
  `GPU completion/prepare lacks per-key source attribution`以及malformed
  `promotion_job_completed`、成功`promotion_flight_completed`和成功
  `ssd_load_complete`。上述probe归属来自直接scheduler事件与request envelope的只读
  对账，不能替代正式funnel的逐key source合同；因此正式物理因果门禁按fail-closed未闭合；
- online/LRU的aggregate external-hit tokens同为1776，不能用该总量掩盖online少112个
  SSD→GPU physical-completed tokens，也不能把online另有的112个CPU-primary tokens
  误写成SSD恢复。七个key后续在`trace-00386`产生衰减ghost反馈，
  但eviction事件仍没有稳定victim request ID，故只能稳定归属恢复probe，不能声称完整
  victim请求归因；
- online的steady request throughput为0.999674 req/s，LRU为0.999490 req/s，二者受1 RPS
  arrival限制，约0.0184%的差异不是吞吐收益。online相对LRU的TTFT mean/p50/p95/p99为
  215.68/184.08/378.16/403.53 ms对199.04/160.97/353.63/389.35 ms；E2E为
  1110.86/1111.68/1501.68/1573.28 ms对1075.56/1041.07/1405.36/1463.76 ms，均更差。

正确性边界仍未闭合：两侧各自相同的30组cold/full-prefill与cache-hit/open-tail诊断都有
3个mismatch（`trace-00033/00241/00337`），其合同明确不是payload oracle；online与LRU的
480个输出digest另有30个不同。两侧长度、身份和runner完整性门禁虽通过，但当前工件没有
per-request same-boundary payload oracle，因此既不能据此判为KV corruption，也不能声明
两策略输出等价。按§1.20停止条件，本轮在首个点停止，不重试、不调参、不增加rate/seed、
不做顺序平衡。

两次point结束后runner登记进程组均消失，已登记mmap和SSD payload均删除且无活动
vLLM/SAVER；但两个server log均有vLLM内部force-kill一个remaining process及一个
`resource_tracker` semaphore warning。只能声明runner自有生命周期及已知文件清理收敛，
不能声明OS级绝对零残留，也不能在没有严格IPC归属时把上游警告归因为SAVER泄漏。

结论：合并和执行链真实生效，但当前在线策略在唯一授权点的SSD子集比LRU少7块，同时另有
7块尚未逐key归属的CPU-primary恢复；旧schema不能证明两组key是一一替换。online延迟更差
且没有可解释吞吐提升；正式逐key source和same-boundary correctness又都不具备资格，故
策略收益与正式门禁均为严格No-Go。

## 1.22 2026-07-28 历史34个CPU/非SSD命中对账与最小时钟A/B书面Go

用户已明确要求对账`af97e2b`历史策略树与`6e23d96`合并树的两份原始scheduler/worker
日志，找出历史online多出的34个CPU/非SSD命中在合并态的去向，并设计最小分层A/B。
两份下载工件的`MANIFEST.sha256`均全部通过；历史
`competition_metrics.json` SHA256为
`0152591ffb8494a32ab74549d78266725a8dffe3f4cf212cb299df5b9c8d2511`，
合并态为`ab2484c17c0f38dc7ee01095bbee8da8906fe1de16af39fcface40476d48fe6d`。

34个worker CPU→GPU块只落在三个历史online请求：

| trace请求 | scenario/state | 历史CPU→GPU | 合并态去向 |
|---|---|---:|---|
| `trace-00207` | `rag` / `rag:shift:recall:doc-a` | 2 blocks / 32 tokens | 该请求生命周期时间窗内有无request ID的24块ready+pending lookup及有request ID的before-I/O fallback，但worker没有CPU→GPU完成 |
| `trace-00287` | `cold_hot_migration` / `cold_hot_migration:shift:recall:set-a` | 16 / 256 | 16个候选key都完成SSD store，但没有SSD load、promotion GPU complete或CPU→GPU完成 |
| `trace-00479` | `cold_hot_migration` / `cold_hot_migration:recall:recall:set-b` | 16 / 256 | 16个候选key没有store/load/promotion或CPU→GPU完成，请求由重算完成 |

旧scheduler事件没有给`external_lookup`写request ID，旧worker
`cpu_to_gpu_complete`又只有timestamp/blocks/tokens，没有request、position或key。因此上表的
request归属来自同一scheduler请求生命周期时间窗的唯一worker完成事件；`trace-00287`和
`trace-00479`的16-key集合来自同请求`policy_feedback`并能与合并态lifecycle逐key核对，
但不能冒充旧worker直接记录的物理key。`trace-00207`的两个确切物理key在旧schema下为
`N/A`，禁止用候选位置推断替代直接证据。

代码差异和事件重放把首要机制假设缩小到ghost时钟：合并审计把ghost eviction observation
与recall age从engine-local access counter修正为scheduler step。历史287次ghost反馈的
weight均值/中位数为`0.234/0.229`，合并态296次为`0.424/0.528`；后半程长prefix recall
批次的累计权重约放大到旧值的三倍，随后`trace-00287`和`trace-00479`候选集合在回访前
多出物理eviction。该证据支持“正确scheduler时钟放大同一长请求内逐key全局FTRL反馈，
导致热集合过度惩罚”的可证伪假设，但单次历史/当前run仍可能受调度非确定性影响，尚不能
作为最终因果结论。

本节Go只解冻两个层次：

1. 增加diagnostic-only的逐request/position/KV-group/key CPU→GPU source attribution，
   将`cpu_primary`和带`job_id/flight_generation`的`ssd_promotion`与worker总量及promotion
   子集精确闭合；任何缺失、重复、来源不一致或计数不闭合令整个点无效；
2. 在同一新commit、trace、arrival、资源和共同recompute profile下只运行两个online点：
   A保持默认`scheduler`时钟，B显式诊断`local_access`；除run ID、端口和隔离目录外只允许
   时钟字段不同。A无效则不运行B，B无效立即停止。

`local_access`只用于证明历史差异是否由时钟造成，不是拟合后直接发布的策略。若它恢复
目标request/key/source签名却没有端点收益，结论只能是“机制解释成立、性能No-Go”，默认
仍保持`scheduler`。若时钟假设成立，下一条结构候选应在正确scheduler时钟上按
request/recall burst归一化ghost反馈，而不是恢复旧错误时钟。不得追加第三时钟、阈值、
rate、seed或正式矩阵；正式goodput、有效上下文搜索、容量、完整消融和最终矩阵继续冻结。

本地阶段性候选已闭合，尚未上云：

- `external_gpu_load_prepared/completed`只在diagnostic funnel记录逐request、logical
  position、完整KV-group、CPU/SSD来源和SSD flight；worker搬运使用physical-key
  blocks/tokens，命中覆盖使用logical-position blocks/tokens，两套账不得互相推断；
- metrics consumer严格核对`:gN/group_index`、完整KV-group、CPU/SSD双账、
  worker physical总量及promotion request/key/job/generation/position；runner只信任同版本
  strict consumer的`valid`结果，并补consumer无法知道的trace request envelope解析；
- 专用`--saver-ghost-clock-pair`固定先跑`scheduler`再跑`local_access`，只允许
  SAVER、diagnostic、connectivity-only、throughput phase、低压力1 RPS；A的
  connectivity、measurement、完整funnel/source attribution、clean commit、point/command
  identity、trace或recompute profile任一失败，B标记`not_run`；
- 两点的victim scoring、recency和探索始终使用scheduler step；只切换成功eviction的ghost
  observation和`on_access` recall age。新增双账/group/position/flight构造全部隔离在
  diagnostic，summary/formal保持旧轻量事件形状，不增加默认promotion热路径开销。

最终本地验证为三份受影响核心文件`132 passed`，全核心`199 tests collected`；
module boundaries、repository hygiene、compileall、两个CLI help及`git diff --check`
通过。独立tester复核两份原始工件各37/37 manifest通过并重放确认`34=2+16+16`；
最终auditor在修复默认热路径提前构造和1 RPS未锁定两项BLOCK后给出
`PASS / NO-BLOCK`。本阶段没有原生GPU结果，也没有新的命中率、TTFT/E2E或吞吐收益；
不得把本地门禁通过写成性能提升。

用户要求在本地阶段性提交后暂停。该提交不推送、不启动云端A/B。恢复工作时的唯一下一步是
先核对本地提交、`origin/gzy`和clean状态，再决定是否推送，并且只运行本节锁定的
1 RPS scheduler→local_access两个online diagnostic点；不得在恢复时追加rate、seed、
第三时钟、阈值或正式矩阵。

## 1.23 2026-07-29 文档收口与本地分支同步

§1.22候选已经提交为`db4ba688e39636b9e8b161c4376d980e37e15039`，提交后工作树干净。
该提交只包含本地诊断合同、测试和证据收口；没有推送，也没有启动云端
`scheduler -> local_access`配对，因此不能声称ghost时钟假设已经被原生A/B证实，更不能
声称命中率、延迟、吞吐或有效上下文得到改善。

本轮用户明确要求全面更新项目文档并将`develop`合并到与`gzy`一致。执行边界为：

1. 按当前代码、原始工件和§1.22更新动态状态、稳定设计/策略/复现合同、实验指南、
   trace说明、AI披露、progress索引和canonical handoff；
2. 纯文档变更只运行链接、路径、CLI、repository hygiene和diff门禁，不重复已绑定
   `db4ba68`的132项聚焦或任何原生实验；
3. 文档提交后只在本地执行`git merge --ff-only gzy`推进`develop`，再切回`gzy`；
   远端引用保持不变，除非用户另行明确要求推送；
4. 正式性能仍为No-Go。文档和分支同步不消费、扩大或替代任何云端实验授权。

## 1.24 2026-07-29 策略回放Stage 0书面Go与本地实现

用户明确要求实施与ljx协作的下一阶段计划。本轮只解冻本地Stage 0，不解冻新策略生产默认、
云端A/B、正式goodput、容量搜索、完整消融或最终矩阵。

当前实现包括：

- 五类v1合同、canonical JSON/SHA及递归future字段拒绝；
- formal v3与真实tokenizer入口、带domain/version的token父链logical ID、reviewed geometry；
- policy不可见analysis metadata/request ID，oracle sidecar只能由显式Belady读取；
- LRU/Belady的full/bounded CPU replacement回放及不含实测时钟的semantic SHA；
- 当前SAVER逻辑重建明确fail closed；
- diagnostic-only `saver.native-eviction-decision.v1`，记录完整候选、signals、native选择、
  fallback、state SHA和decision ID→成功`policy_eviction_applied`；SAVER另保留学习feedback，
  LRU不产生学习事件；
- 实测cost profile，以及复用既有raw source aggregator的
  request/position/group→logical key规范化和prepared→completed对账。

本轮没有修改SSD、codec、promotion状态机、payload、allocator、ref或生产策略默认值。
summary模式不生成大candidate事件；finished victim的最后request/position绑定只在
diagnostic维护。逻辑/native key、每行geometry、完整KV groups、prepared/completed时间、
SSD job/generation和unknown映射均fail closed。

详细边界见
[策略回放合同](policy-replay-contract.md)和
[Stage 0实现报告](analysis/2026-07-29-policy-replay-stage0.md)。
当前尚未物化真实Qwen3-4B Stage 0工件、未取得完整native reference snapshot，也没有
LRU/current逐decision重现或任何性能结论。下一步是完成本地独立审计、提交并推送`gzy`；
之后等待单独书面Go再做一次原生snapshot资格，不能直接开始SIEVE/LHD或云端收益A/B。

## 1.25 2026-07-31 策略Stage 1本地实现

用户已明确要求实施此前冻结的下一阶段改进计划。本轮授权只覆盖本地代码、合同、测试和
文档，不包含云端、正式Qwen物化、生产默认策略、原生A/B或正式性能实验。

已完成：

1. 新增`policy-eval-run/evaluation/comparison/alpha-selection`四类工件，绑定trace role、
   layout、模型/geometry、capacity/mode、策略源码/config、cost和semantic SHA；
2. 分离普通resident hit与从token 0开始的continuous usable prefix；cost profile升级为
   v2并绑定raw samples SHA；资格路径重聚合逐字核对，净收益从avoided recompute中扣除
   CPU→GPU load和decision CPU，旧v1只兼容读取、不具净收益资格；
3. 固定`policy-heldout-v1`：Qwen3-4B指定revision、480×4096、128 suffix、32 output、
   high-burst、2 RPS、seed 20260731、固定Synthetic adapter、salt与五个phase的scenario
   轮换；任何参数或内容适配器漂移
   fail closed，canonical默认布局保持不变；
4. 实现`SIEVE exact`、事务式byte-aware ARC、可解释value-density v2及连续prefix-density
   v3。v3只允许alpha 1/2/3，使用已观测access和成功feedback维护有界shadow，不读取
   oracle/future/request ID；
5. diagnostic producer补齐完整resident/candidate signals、current FTRL/RNG前态、
   native position mapping、filter和selected→applied终态；snapshot materializer只接受
   raw事件并要求唯一scheduler owner，reference replay独立重现LRU/current-SAVER；
6. CLI补齐`analyze/compare/select-alpha/materialize-snapshot/reference-replay`；
7. 新断言合并进现有测试函数，收集总数严格保持200。

独立tester曾复现两项阻断并已关闭：一是可编辑evaluation自报clean/cost/semantic可绕过
三方门禁；二是snapshot可脱离raw/access或缺逐key applied事件。当前`compare/select-alpha`
强制从source artifacts重算；calibration先用冻结tokenizer/Synthetic adapter、480×4096、
suffix128/output32、high-burst 2 RPS和seed42重生成逐字核对，heldout再用其独立冻结参数
重生成原trace，
再重新物化access逐字比对、重建每步
resident/candidate context并重跑三方decision semantics；snapshot绑定access/raw SHA且
reference replay重新物化逐字比对；逐key applied、terminal closure、
resident/position-mapping和candidate/selected集合闭合。

最终审计同时确认当前raw native链尚无runner/spec resolved revision/config/tokenizer及
token-derived native content hash/namespace authority。相同request ID/position不能证明
相同内容，因此snapshot明确固定`native_ab_eligible=false`，P4当前为`unsupported/N/A`；
这不是已完成的正式native reference资格。可选physical reconciliation还必须与snapshot的
access/run/commit/dirty/model一致，并在reference replay重新提供。

当前本地验证：

```text
python -m pytest \
  tests/test_saver/test_core_learning_and_runner.py \
  tests/test_saver/test_core_metrics_and_runner.py -q
103 passed

python -m pytest tests/test_saver --collect-only -q
200 tests collected

python -m pytest tests/test_saver -q
200 passed

module boundaries、repository hygiene、compileall、policy_replay CLI help、
git diff --check：passed

最终独立tester：`NO-BLOCK`；最终独立auditor：`NO-BLOCK`。tester另用稳定测试tokenizer
分别对canonical calibration（seed42）和policy-heldout-v1（seed20260731）执行
480×4096双生成，均确认deterministic；伪造聚合cost p50但保留原raw samples会被
`raw sample re-aggregation`拒绝。
```

该证据只证明本地合同和回归闭合，不证明ljx首轮策略结论，也不证明任何命中率、有效上下文、
吞吐或延迟提升。详细实现、首轮结果解释、gzy/ljx分工及P2-P5门禁见
[Stage 1分析](analysis/2026-07-31-policy-stage1-implementation.md)和
[阶段报告](progress/005-policy-replay-stage1.md)。

下一次允许的实验动作仍需用户明确Go。若解冻，顺序固定为canonical calibration选择alpha、
一次heldout比较、补齐native revision/content authority后再做LRU/current原生snapshot
100%重现，三者都通过后才讨论显式非默认
production adapter和单固定点原生A/B。任一身份、cost、semantic、fallback、continuous
prefix、Belady普通命中上界、native mapping/state digest或selected→applied门禁失败立即停止。

## 1.26 2026-08-02 ARC-LRU有界窗口v2

用户明确要求由gzy接手并完整实施2026-08-01 ARC full/bounded审计报告中的改进。行动起点为
`HEAD=origin/gzy=e1034f09e6b3c43ef27e4c67616d5a31055d1431`且工作树clean；本轮只修改
本地离线回放、合同、测试和文档，没有SSH、云端、正式Qwen物化、生产默认策略或原生A/B。

实现检查点`10abfc6`完成：

1. 新增`arc-lru-window.v2`，`arc`短别名切换到v2；`arc-byte-aware.v1`保留历史
   full/bounded语义用于旧工件复核；
2. bounded选择只遍历`EvictionContext.candidates`，使用已提交`p`形成窗口T1/T2目标，
   窗口外resident/ghost逐对象身份和B1/B2比例均不能改变当前victim或digest；incoming ghost
   投影只在成功insert后成为下一决策状态；
3. T1/T2/B1/B2字节、计数和fingerprint增量维护；选择扫描量为`O(window)`；full保留为
   完整ARC诊断；
4. eviction/insert/fallback事务绑定`event_seq`；迟到、重复、串线、partial、失败insert和
   LRU fallback均按真实resident变化闭合，不错误学习ghost或提交暂态`p`；
5. 新增两个window schema、validator和`compare-windows` CLI，从canonical access及逐行
   decision trace重建resident、候选、普通命中和连续prefix，拒绝decision/evaluation篡改；
   该跨mode报告固定没有成本和原生资格。

验证：两个相关文件`103 passed`、严格收集`200`项、全集`200 passed`；module boundaries、
repository hygiene、compileall、CLI help和`git diff --check`通过。独立architect确认有界
复杂度、反馈事务、fallback和legacy兼容`NO-BLOCK`；独立tester复跑103项并核对200收集项，
对source-first重算给出`NO-BLOCK`；独立design确认合同、CLI、schema和文档一致。
最终独立auditor另发现window comparison的独立validator允许事后把`cost_available`改为true；
当前已强制跨mode窗口诊断的成本资格恒为false并补篡改负例，该阻断已关闭。

详细证据见[ARC-LRU有界窗口v2实现与审计](analysis/2026-08-02-arc-lru-window-v2.md)及
[阶段报告](progress/006-arc-lru-window-v2.md)。旧`e1034f0`的bounded/full数字对应旧语义，
不能继承为v2性能结论。本轮没有重跑其数GB decision工件，也没有形成cost、heldout、native
snapshot、吞吐、有效上下文、物理命中或延迟收益。

当前唯一任务是冻结本地提交并等待明确指令。后续若书面解冻，只先在canonical calibration
对bounded v2运行两次相同配置，要求fallback为0、语义SHA一致和source重算闭合，再加载同一
cost profile比较LRU/Belady；通过后才允许固定heldout。隐藏状态影响victim、扫描量随完整
resident/ghost增长、语义不稳定、身份/指标不闭合或旧数字被冒充为v2成绩时立即停止。

## 1.27 2026-08-03 ARC-LRU v2云端确定性复验

用户明确要求执行§1.26预锁定下一步。先将`10abfc6`、`937e9b7`、`bf8f9a4`和`02831a5`
推送到`origin/gzy`，再于云端新建detached clean worktree
`/root/proj21-arc-v2-02831a5`。本地`AGENTS.md`和`CLAUDE.md`只作为ignore的执行规范同步到
云端，二者SHA一致，未进入Git。

固定访问流、容量和几何：

- access SHA `422ace7f2188d8f088d3f26430aa3b6a710361afba48461208a3034be25a688b`；
- access manifest SHA `330274b47f3b3773d4de05fd67f49b7dc350e50cc42f7a9fc1fda09f7dd6fba8`；
- trace SHA `90323fa739063b975254ea33830633a7e187e190b2048ca21e14ae975ee6b978`；
- Qwen3-4B revision `1cfa9a7208912126459214e8b04321603b3df60c`，16 token/block，
  `2,359,296 bytes/block`；容量`1,073,479,680 bytes`即455块；
- 策略`arc-lru-window.v2`，mode `logical_production_bounded`，trace role
  `calibration`，无oracle、无cost profile。

两遍运行都返回0、stderr为空、decision validator通过。第1遍语义SHA为
`ab6d3bed798261d15ae0c0eab545b6dbfd240281bf2939cfcdc6839b5fe45952`；第2遍用该SHA作为
expected硬约束并逐字复现。两遍fallback均为0，49,274次决策、普通命中`1,170,416`
tokens（`59.5304%`）、连续前缀命中`1,169,344`tokens（`59.4759%`）完全一致；source-first
overall、五阶段和六场景也逐字一致。

旧`arc-byte-aware.v1` bounded与v2逐decision比较有`9,162 / 49,274`次selected victim不同，
首次分叉在第17,632次决策，但两版overall/phase/scenario命中仍逐字相同。因此v2修正了
内部ARC轨迹，却没有在本校准负载上形成命中收益。v2两次选择区间总计时平均`5.616 s`，
旧v1单次为`52.261 s`，描述性下降`89.25%`；P95从`1,106.94 us`降至平均`131.24 us`。
该数字只属于离线策略选择开销，不能外推为原生vLLM请求延迟或吞吐。

详细身份、SHA、阶段/场景切片和方法见
[ARC-LRU v2云端确定性复验](analysis/2026-08-03-arc-lru-window-v2-cloud-repeat.md)。原始工件位于
`/root/autodl-tmp/arc-v2-bounded-calibration-02831a5/{r1,r2}/`。结束时没有活动
`policy_replay`或vLLM进程；云盘约余`3.9 GB`，旧full决策工件单份约`9.4 GB`，因此按
停止条件不删除工件、不强行续跑full/LRU/Belady。

本节证据收口提交推送后，当前唯一任务恢复为冻结工件并等待明确新任务。下一实验动作必须
先取得与当前commit/trace/geometry绑定的raw cost samples，并准备至少约`20 GB`安全余量，
再按同一身份
运行LRU、v2 bounded、v2 full诊断和bounded Belady。cost/semantic/source/identity任一不闭合，
或calibration相对LRU仍无命中/净节省收益，即停止，不进入heldout或原生A/B。

## 1.28 2026-08-03 LRU、v2 bounded/full和Belady成本校准

用户明确要求继续§1.27预锁定下一步。云端仍使用detached clean
`/root/proj21-arc-v2-02831a5`，没有触碰原有脏工作树。先在同一RTX 4090、Qwen3-4B
revision和4096-token低压力trace上取得真实动作事件；5个recompute、9个CPU load、2个
SSD load和89个SSD store样本经来源清单绑定，成本profile SHA为
`f24450220054d26ed7dc18da601a459efc969e278835ec5021b62959b655ecf3`。当前净节省公式只使用
recompute P50、CPU load P50和策略选择区间elapsed；SSD样本不进入该公式，2个SSD load
样本也不足以声明稳定SSD时延。

四组共用§1.27的access/trace/geometry和`1,073,479,680 bytes`容量，各运行两遍并以第一遍
语义SHA硬约束第二遍，fallback均为0，decision/run/evaluation validator与source重算闭合：

| 策略 | 普通命中率 | 连续前缀命中率 | 选择累计elapsed | 估算净节省 |
|---|---:|---:|---:|---:|
| LRU bounded | 59.4434% | 59.4434% | 0.5256 s | 71.7281 s |
| v2 bounded（64） | 59.5304% | 59.4759% | 5.3581 s | 66.9352 s |
| v2 full（455，诊断） | 57.1257% | 53.7695% | 64.3578 s | 0.9994 s |
| bounded Belady oracle | 60.6071% | 60.5493% | 2.6559 s | 70.9421 s |

v2 bounded相对LRU仅多`1,712`个普通和`640`个连续命中tokens，选择累计elapsed却多
`4.8325 s`，估算净节省少`4.7929 s`（`-6.682%`）。因此连续前缀门禁勉强为正，但
`net_prefix_saved_above_lru`明确为false；按合同在calibration停止，不生成heldout、不运行
原生A/B。这里的净节省是离线成本代理，不是原生GPU或请求性能结论。

full/bounded source-first比较另使用相同diagnostic role的bounded副本闭合authority。两组从
`event_seq=2657`分叉，48,746个共同决策中48,195个（98.87%）选择不同victim；bounded
所有49,274次选择都截断为64候选，full所有52,229次选择都查看455块。bounded相对full
普通/连续命中为`+2.4048/+5.7064 pp`，选择累计少约`59.000 s`，五阶段和六场景的连续
命中均更高。窗口比较合同仍固定为跨模式诊断、无成本/原生claim资格。

bounded Belady相对v2普通/连续命中观测差为`+1.0767/+1.0734 pp`；continuous差只作诊断，
不是硬上界。合同可证明的是v2连续命中距离Belady普通命中上界还有
`22,240 tokens / 1.1312 pp`。这说明64候选内仍有未来复用预测空间；Belady读取未来，
不可部署，也不代表SAVER在线Ghost+FTRL。

完整证据见
[LRU、ARC-LRU v2与Belady校准对比](analysis/2026-08-03-policy-calibration-lru-arc-v2-belady.md)。
云端工件根为`/root/autodl-tmp/arc-policy-calibration-02831a5/`。窗口报告SHA分别为
`0c926113...a0b32`和`43c9ee43...c3bec`，对应validator通过。source报告和SHA闭合后删除
五份可再生decision JSONL及临时成本trace，共约`13.97 GB`；保留canonical access/oracle、
原生raw成本、cost profile、manifest、evaluation和窗口报告。工件根由约`14 GB`降至
`46 MB`，数据盘可用空间由约`28 GB`升至`41 GB`，结束时无活动policy replay、vLLM或GPU
计算进程。

当前唯一任务恢复为冻结本轮证据并等待明确指令。当前v2 bounded不追加seed/rate、heldout
或原生A/B；下一结构候选必须先在相同calibration上同时超过LRU的连续前缀命中和估算净节省。
未经新的书面Go，不实现生产默认策略，不启动goodput、容量搜索、完整消融或最终矩阵。

## 2. 当前架构

唯一主数据面是`saver-offload`：

```text
vLLM Scheduler / OffloadingConnector
        |
        v
SAVEROffloadingSpec
  ├─ SharedOffloadRegion：canonical完整KV block的CPU primary
  ├─ SAVERSSDSecondaryTier：完整块SSD backing、checksum、索引与恢复
  ├─ PromotionManager：prefix容量预留、shared flight、有界等待与fail-open
  ├─ MLTHandler：能力/正确性/相对性能门禁后的GPU传输
  └─ PolicyAdapter：PolicySignals -> SAVERDecision
        |
        v
Ghost追踪 + 在线乘法权重 / 确定性LRU
```

- 不修改vLLM源码，复用其公开Offloading生命周期和canonical shared region。
- CPU是vLLM要求的primary ready层，SSD是SAVER实现的secondary backing层。
- 正命中必须把完整payload真实恢复到GPU；catalog、APC counter或策略事件都不算外部命中。
- 策略只请求准入、保护、驱逐和加载，不直接修改payload、索引、引用计数或异步状态。
- 在线服务当前仅有`identity-v1` codec；量化/压缩模块仍是离线算法，未进入主路径。
- 旧`SAVERConnector`、`SAVERConnectorV2`及其第二套payload/catalog/storage数据面已从活跃树
  退休，仅能通过Git历史和历史索引查阅。

## 3. 已完成且可复用的事实

### 3.1 代码与仓库收敛

- 唯一主路径、模块边界检查、repository hygiene和runner职责拆分已经落地。
- SSD区分`run`与`restart`语义，使用完整块、namespace、checksum、原子发布和有界队列。
- request/prefix级准入、真实重算成本、有界owner、prefix容量预留、shared flight、
  promotion/read优先和后台写预算已进入主路径。
- short-write与queue saturation有安全故障hook；resource-skipped不会伪装成resident或命中。
- MLT为`auto/on/off`三态；`auto`会做正确性和相对native性能门禁，慢时明确回退native。
- 比赛四项指标、系统开销、trace身份、逐请求正确性和SLO边界已有结构化schema与runner；
  这表示“可采集”，不表示已有正式成绩。
- 本地与原生Linux在策略配对提交`c0c57ce`均为`720 passed`。此数字绑定该提交，文档变化
  不需要重复运行全套。

### 3.2 原生Linux证据

证据按提交分层，不能合并成一个虚构的“当前候选全通过”：

| 能力 | 绑定提交 | 结论 |
|---|---|---|
| short-write、queue saturation、native-copy三级恢复、MLT分类/严格功能 | `f5c3ea7` | 通过；`auto`在当次环境因MLT/native=1.527回退native，`on`严格双向功能通过 |
| promotion约30秒固定等待修复 | `7b2dcd3`，含`a30b155` | 同一480请求trace通过，queue p95从约30秒降为1.198 ms |
| 在线策略/LRU同数据面配对入口 | `c0c57ce` | 合同和连通性通过；两者物理结果相同，未证明在线策略收益 |
| restart/corruption、shared-flight、partial-prefix、MLT合并资格 | `db87c70` | 同提交原生最小资格通过；真实crash-phase/orphan跨重启仍不支持 |
| 正式point same-boundary fail-closed | `ec027e9` | runner合同与聚焦测试通过 |
| per-request same-boundary probe本地候选 | `4f0d647` | 实现、62项专项、16项相关聚焦和独立审计通过；真实GPU运行未做 |
| per-request same-boundary原生正例 | `c947811` | 两个固定pair的真实Qwen3-4B SSD→GPU因果链、same-boundary输出和逐请求归属通过；仅为正确性资格 |

promotion复验的关键事实：

- 480/480请求、零错误、exact arrival；
- 最大dispatch lag 2.392 ms；
- promotion queue mean/p95/p99/max为0.732/1.198/1.901/1.996 ms；
- demote/promote为342/561，physical external-hit为9680 tokens；
- 57次plan reservation全部释放，reserve后I/O stall为0。

这些是单GPU、单模型、特定资源合同下的功能与结构性诊断证据，不是正式goodput或最终性能。

### 3.3 在线策略配对事实

在线策略与LRU在同一SAVER数据面、相同trace、资源、到达过程和SLO下完成首次低压力配对：

- 两点均480/480、零错误、SLO成功率1.0；
- demote/promote、external-hit、SSD→GPU completed完全相同；
- 在线策略产生281次Ghost命中和281次权重更新，LRU为0；
- goodput基本相同，在线策略的CPU与迁移开销略高。

因此只能说明学习链真实活动、配对runner可用。不能说明在线策略优于LRU，也不能把权重变化
当成物理收益。v2六类场景仍主要共享同构A→B→A骨架，只保留为兼容的连通性候选。

### 3.4 场景trace v3候选

`15e6b3b`起新增v3而不改写v2历史语义：

- 480请求外层保持6场景 × 5 phase × 16角色，六场景改为不同状态机；
- RAG建模热点/相似文档/一次性噪声，conversation使用严格增长turn链，Agent使用共享system
  prefix和工具分支/失败重试，代码扫描使用repository/directory/file层级，多租户分离公共
  platform parent和tenant-private member，冷热迁移使用A→B→A和分段arrival scale；
- 每条请求保存state、reuse intent、family/parent、session/tenant、interference/pressure，
  以及与此前同family内容的最大token-ID LCP、来源request ID和SHA；
- manifest保存prefix lineage、状态机、逻辑working-set单位和arrival segments；loader与
  runner重算catalog/SHA/prompt、state machine、pressure contract和去标签拓扑身份；
- scenario/state汇总把成功`promotion_gpu_load_completed`的真实`tokens`作为物理完成证据，
  与策略action计数分离，纯promotion事件不能通过策略归属门禁；
- 独立审计发现的catalog绑定、conversation因果顺序、Agent自父/重试链、RAG与冷热迁移
  标签同构及promotion字段/门禁问题均已补回归；相关6个测试文件为175 passed，随后完整
  `python -m pytest tests/test_saver -q`为740 passed，模块边界、repository hygiene、
  compileall、相关CLI help、Markdown相对链接和`git diff --check`通过。

本地阶段只证明了合同；一次Qwen3-1.7B tokenizer尝试因本地文件是Git LFS指针而失败，没有
生成或采信工件。随后`db87c70`已在云端用实际Qwen3-4B snapshot重新物化并验证
tokenizer/LCP，实际KV geometry与CPU/SSD容量压力也已取得单GPU原生资格和一次固定顺序策略
校准的开发期证据；这仍不是顺序平衡、多seed或SLO边界证据，因此v3仍不是正式性能trace。

### 3.5 Persistence gate本地补强

- run1/run2现在在账本回放前拒绝任意`ssd_load_rejected`，不会再因rejected key随后从
  ledger和最终index消失而错误接受restart点；
- run3以未损坏key的`ssd_load_complete → promotion_gpu_load_completed`因果token总量作为
  `external_hit_tokens`下界，并把该值写入证据；aggregate指标当前没有key级归属，因此这是
  现有遥测可实现的最窄覆盖门禁，不能表述为逐token来源拆分；
- `tests/test_saver/test_persistence_gate.py`为23 passed；SSD
  restart/corruption/checksum/orphan/event/publication选择集为26 passed、32 deselected。
  模块边界、repository hygiene、compileall、persistence gate CLI help和
  `git diff --check`通过；最终独立auditor无阻断。v3候选已有的175项聚焦和740项全量没有
  因切换窗口重复运行。

### 3.6 `db87c70`原生合并资格

本地修复提交`db87c70`已推送，云端使用detached clean worktree
`/root/proj21-persistence-db87c70`完成同提交最小合并资格：

- Qwen3-4B实际snapshot与`Qwen2Tokenizer`物化v3 high-burst bundle：480请求，trace SHA
  `90323fa7...`，arrival offsets SHA`8cf9a279...`；loader与运行时tokenizer重算确认
  token-LCP、eligible reuse、family/parent lineage、状态机、pressure和arrival均通过；
- restart/corruption三运行通过：run1/run2均无`ssd_load_rejected`；run2在首次store前恢复
  1466个run1 key；run3只有目标checksum rejection和quarantine，93个未损坏causal key形成
  1376 causal tokens，aggregate external hit为1504；三次均exact；
- SQLite与`.saver`独立对账均为1466个唯一key/1466个文件，无missing或unindexed文件；
  persistence gate的1509项MANIFEST SHA全部通过；
- shared-flight通过：两个consumer共享一个flight，8个key各只物理读取一次，终态归零；
- partial-prefix通过：127个请求逻辑块只恢复位置0的一个完整块、16 tokens，尾部重算且终态
  归零；
- MLT相同4 GiB资源下`off`完成native三级恢复，`auto`因实测比值1.469回退native且保留三级
  恢复，`on`完成严格MLT双向三级恢复；三点均8个GPU completed blocks和128 external tokens。

首次3 GiB MLT off定点因当前固定工作集发布1474块、目标被容量LRU淘汰而没有恢复，工件保留，
不计为资格通过；按实际完整块字节计算后只重试一次4 GiB并通过。以上全部是功能资格，不是
性能、goodput或容量结论。真实crash-phase和after-publish orphan跨重启仍为
`unsupported/N/A`。

### 3.7 v3最小online/LRU校准

配对runner只接受`low_pressure` connectivity bundle，因此使用同一Qwen3-4B tokenizer、
seed 42、480条场景内容和4096 token长度额外物化低压力arrival版本。其trace SHA为
`30295e86...`、manifest SHA为`4dd8fe0c...`、arrival offsets SHA为`0838dce8...`；
token-LCP、eligible reuse、prefix lineage、状态机和arrival合同通过，且除
`arrival_offset_ms`外与已验证high-burst bundle逐请求相同。

固定online→LRU、相同数据面和4 GiB SSD的唯一配对点通过开发期硬审计：

- 两点均480/480、零请求错误、SLO fraction 1.0、exact arrival、资源有效，且为clean
  `db87c70`；
- online/LRU均有16064 aggregate external tokens和198个SSD→GPU completed keys；
  可按`scenario|state|reuse_intent`归属的promotion分别为48/47个事件、11424/11088 tokens；
- LRU的Ghost、FTRL和weight update均为0；online有898次更新，只证明学习链活动；
- 300个state cell中6个物理恢复key/position/token集合不同，其中5个为明确
  `recall_probe`；online/LRU的promotion block总量分别为714/693；
- 两点I/O、事件和parse failure均为0，promotion reservation/release为48/48与47/47，
  无duplicate terminal、30秒stall或遗留run slab。
- 本次serving结果只证明identity、输入/输出长度和无请求错误；per-request
  `same_boundary_correctness`不可用。两策略均在30个cold/full-prefill→cache/open-tail
  diagnostic pair中的相同2个请求`trace-00033`、`trace-00337`出现digest差异，这按代码合同
  不是payload correctness oracle；两个独立策略run另有20个跨run输出digest差异，也因没有
  相同per-request cache/numerical boundary而只记为diagnostic。同提交的
  shared/partial/MLT/persistence专项功能资格已有exact证据，但不能替代本次480请求的
  per-request same-boundary证明。

eviction victim事件仍没有稳定request ID，按scenario/state/probe的victim归属为`N/A`；
本轮使用请求归属的`promotion_gpu_load_completed`物理分叉满足开发期校准停止判据。两点
aggregate external token相同，固定顺序单次校准不能证明online更优、goodput收益或稳定性。
审计位于`/root/proj21-policy-pair-v3-db87c70/calibration-audit.json`，SHA
`42f85a53...`；输出边界附加审计SHA为`8c401f48...`，29项MANIFEST SHA全部通过。

### 3.8 正式point的same-boundary fail-closed门禁

本地runner审计确认：`_analyze_trace_outputs`正确地把普通480请求的cold/full-prefill与
cache/open-tail比较标记为`same_boundary_correctness.available=false`，但此前
`_run_goodput_point`没有消费该字段，正式point可能在缺少权威payload oracle时继续进入
goodput搜索。当前修复只收紧runner合同，不伪造新证据：

- 正式point要求same-boundary evidence为字典，且`available is True`和`passed is True`；
- evidence不可用、失败、缺失或错误地标记为非必需时，point先落盘，再立即中止rate search；
- `connectivity-only`和显式`--diagnostic`仍允许该证据为不可用，但结果必须保留门禁对象和
  原因，且不得形成性能claim；
- cross-boundary digest、跨run digest、专项功能资格和aggregate external tokens都没有被
  提升为本次480请求的same-boundary oracle；没有修改vLLM、SSD或codec状态机。

独立tester在最终补强后验证`tests/test_saver/test_competition_metrics.py`为132 passed，
`tests/test_saver/test_trace_pair_diagnostic.py`为8 passed；新增same-boundary选择集为
12 passed、120 deselected。没有重跑既有175项trace聚焦或740项全量测试。

### 3.9 分支同步检查点

- `gzy`上的`ec027e9`已推送；
- `develop`原为`7b2dcd3`且是`gzy`的直接祖先，使用`git merge --ff-only gzy`无冲突快进，
  没有生成额外merge commit；
- `origin/develop`已推送到`ec027e9`，随后工作树切回`gzy`；
- 随后的本次纯文档检查点也按相同顺序同步两个分支；最终四个引用以本文所在提交为准，
  当前切回`gzy`且工作树干净；
- 该操作只移动分支引用，没有代码变化，因此没有重复运行132+8、175或740项测试，也没有
  启动云端实验。

### 3.10 可审计same-boundary probe本地候选

`4f0d647`新增独立的`saver-same-boundary` diagnostic producer，不接入正式goodput搜索，
也不产生性能claim。每个选定trace pair按以下顺序串行执行：

1. cold primer；
2. 同prompt的GPU-resident reference；
3. 内容按pair隔离、请求数和阶段等待均有界的tier-stress pressure；
4. 同prompt的candidate。

门禁从当前run的原始JSONL绑定candidate的
`promotion_gpu_load_completed`，只接受受限request envelope，并要求成功事件的key、
logical position和token geometry与完整cache block边界一致。primer/reference不得出现
promotion。reference与candidate的原始SSE均须严格重解析，重建后的全文、usage、SHA和
UTF-8长度必须一致；primer/reference/candidate还必须绑定同一prompt和真实runtime
token-ID SHA。

runner在启动服务前用本地真实tokenizer重算完整v2/v3 trace的token-LCP、eligible reuse和
lineage；服务停止并等待后才读取稳定metrics，落盘前再次核对完整trace/manifest身份。每个
`process_start`都必须字段完整、clean且commit/model与runner一致。首轮独立审计发现的block
越界、伪造SSE、primer漂移、live metrics、manifest TOCTOU和不完整process identity六类
false-accept路径已全部补反例并关闭。

本地最终验证为：

- `tests/test_saver/test_trace_pair_diagnostic.py`：62 passed；
- `tests/test_saver/test_saver_bench_model_args.py -k 'trace_pair or service_gate'`：
  16 passed、90 deselected；
- `compileall`、module boundaries、repository hygiene和`git diff --check`通过；
- 最终独立只读审计无代码级提交阻断。

这些结果只证明producer合同和fail-closed实现，尚未证明真实Qwen3-4B服务中的GPU-resident
reference、SSD→GPU promotion、进程停止后shard静默或最终工件对账。

### 3.11 首次原生probe失败检查点

`581a7b8`已推送并在`/root/proj21-same-boundary-581a7b8`建立detached clean worktree；
原`/root/autodl-tmp/proj21`仍停在`5a1727a`并保留全部未知修改。原生专项单测为62 passed，
随后只启动一次Qwen3-4B最小diagnostic，失败后立即停止且没有重跑。

失败工件位于`/root/same-boundary-probe-581a7b8`。两类前提同时失败：

- 真实vLLM冷请求会在usage中省略整个`prompt_tokens_details`，既有sender按
  `cached_tokens=0`处理，但新增strict SSE parser错误地把缺失details判为非法；因此
  primer、每pair首个pressure和full-prefill candidate被runner误报失败；
- 本次临时资源参数`CPU=0.25 GB`小于一个4096-token Qwen3-4B KV前缀，server log持续报告
  `cannot store blocks`；raw事件没有SSD publication或candidate promotion，不能形成物理
  correctness证据。

服务已由runner终止，未留活动vLLM/SAVER进程；失败工件和原始JSONL保留。下一步先修复
“details整体缺失即严格解释为0”的协议合同并补真实帧正反例，再使用至少能容纳一个完整
前缀的CPU/SSD资源合同运行同一最小probe。不得把这次失败解释为模型输出、promotion或性能
结论。

本地已完成该最小协议修复：仅在整个`prompt_tokens_details`字段缺失时解释为
`cached_tokens=0`；字段存在时仍必须为object，且`cached_tokens`必须是非负严格整数。
真实冷帧正例及空object、非object、错误计数类型反例均已覆盖。聚焦验证为trace-pair
68 passed、相关CLI 16 passed/90 deselected；`compileall`、module boundaries、repository
hygiene和`git diff --check`通过。该修复不改变SSD、codec、manager或policy状态机。

### 3.12 修正资源后的原生probe仍然失败

SSE修复以`1b2af61`推送；云端在`/root/proj21-same-boundary-1b2af61`建立detached clean
worktree，专项测试为68 passed。随后只使用原两组pair运行一次修正资源后的diagnostic：
`CPU=1.5 GB`、`SSD=4.0 GB`、MLT off，其余模型、trace、上下文、输出长度和执行顺序不变。
门禁失败后立即停止，没有重跑。

第一组RAG pair完整通过：reference和candidate均为4096 cached tokens，candidate有且仅有
一次成功的SSD→GPU promotion，事件精确归属165 blocks/2640 tokens，输出payload逐字节一致。
第二组code-scan pair失败：reference为4080 cached tokens，candidate为0且无promotion，
candidate输出退化为与cold primer一致而非reference一致。raw telemetry对第二组candidate
记录`cpu_pressure_no_ssd_budget`；此时SSD目录约占3.9 GiB，说明当前串行两-pair
pressure/容量合同没有为第二组保留可审计SSD目标，而不是形成了第二个正确性证据。

失败工件位于`/root/same-boundary-probe-1b2af61`，`MANIFEST.sha256`九项全部校验通过；
核心report SHA为`4b65f7446f62bf8251a3bdbd4604ed4f214fdfbd71bfa5620a1d0e395f17fd5c`。
raw JSONL无解析错误，run/commit/dirty/model及tokenizer身份检查通过；runner已终止服务，
没有活动vLLM/SAVER进程。原云端脏树仍保持`5a1727a`及全部未知修改。不得把第一组局部通过
外推为整个probe通过，也不得增加容量、pair或seed掩盖第二组失败。

### 3.13 云端磁盘清理检查点

停止后执行跨系统盘和数据盘的只读深度盘点，再只删除已确认可再生或已被新资格替代的
payload：

- `/root/.cache/uv`下载/构建缓存及本轮
  `/root/saver-ssd-same-boundary-1b2af61` SSD scratch；
- clean旧worktree`proj21-adaptive-diag-656c50e`内四个2026-07-18 run的
  `runtime`/`server-runtime`目录，保留worktree和小型结果；
- 已被`db87c70`资格替代的旧P6 fault、persistence、shared-flight和partial-prefix
  evidence中的`ssd`/`corrupt-ssd` payload，保留JSON、日志、MANIFEST和artifacts。

系统盘可用空间由2,315,239,424增至16,907,194,368 bytes（93%→48%），数据盘由
1,469,247,488增至31,290,335,232 bytes（98%→42%）。旧P6 evidence因原始SSD payload被
裁剪，不再视为自包含可回放工件；当前权威
`persistence-v3-db87c70-20260724-184259`、`db87c70` shared/partial结果和
`saver-persistence-db87c70`均未删除。Qwen3-4B snapshot、Python环境、两次same-boundary
失败报告、最新clean worktree及原云端脏树也均保留；vLLM 0.23.0导入复核通过，无活动
runner。

2026-07-25按交接记录再次只读复盘两块盘：root overlay约余16 GiB，数据盘约余30 GiB，
仍无活动vLLM/SAVER/competition runner。盘点发现旧Qwen3-1.7B Hugging Face缓存约
3.8 GiB；当前same-boundary及已解冻后续步骤固定使用Qwen3-4B，且无进程引用该旧
snapshot，因此只删除精确目录
`/root/autodl-tmp/proj21/.hf_cache/hub/models--Qwen--Qwen3-1.7B`。删除后数据盘约余
33 GiB、使用率42%→35%。Qwen3-4B snapshot、Python环境、全部当前权威证据、clean
worktree和原脏树均未改动；没有继续删除用途或证据身份不明确的目录。

### 3.14 `d22b2a1`原生same-boundary前置门禁停止点

用户明确要求开始云端原生验证后，先在RTX 4090 24 GiB、driver 595.58.03、12 CPU
cgroup、90 GiB memory cgroup、vLLM 0.23.0、LMCache 0.4.7和真实Qwen3-4B snapshot上完成
只读盘点。原`/root/autodl-tmp/proj21`继续保持`5a1727a`及全部未知修改；本轮只新建
detached clean worktree`/root/proj21-same-boundary-d22b2a1`。真实tokenizer重算继续确认
480请求v3 low-pressure trace SHA`30295e86...`、manifest SHA`4dd8fe0c...`，两组RAG与
code-scan exact pair均为4096 tokens；云端同提交组合聚焦回归为`346 passed`。

随后只运行一次固定资源的原生diagnostic：Qwen3-4B、context 4096、output 32、
CPU 1.5 GiB、每pair独立4 GiB run-mode SSD root、MLT off，且没有传入持久化
`--saver-ssd-root`。pair 0按门禁失败后立即停止，pair 1从未启动，没有重跑或修改容量、
pair、seed：

- primer为0 cached tokens，GPU-resident reference为4096 cached tokens；candidate成功
  返回32 tokens但cached tokens为0。三者输出SHA均为
  `f56e56bdc962dcf505d3f326fc65aead692fae1910d986815f54465d3b14b294`，SSE重解析、
  请求和输出长度检查通过，因此不是模型输出错误；
- scheduler adapter在`1785043392251634830 ns`权威记录
  `gpu_local_tokens=0`；manager随后在任何SSD load/GPU transfer前以
  `not_ssd_only_same_boundary`拒绝。失败事件绑定完整256-key candidate prefix；
- 这256个target key在门禁前都已出现成功`ssd_store_complete`，没有
  resource/policy-skipped；从256条candidate lookup重建可见91个块仍为CPU primary ready，
  其余165个落在SSD/missing侧。当前合并failure code没有直接拆出二者，也不能证明165个在
  门禁时仍全部resident。当前pressure合同没有把完整目标prefix变成SSD-only，不得把
  “曾发布SSD副本”误写成“当前只能从SSD恢复”；
- 没有resident receipt、gate-passed、SSD load或GPU promotion事件，candidate按合同全量
  重算。终态snapshot的owner、flight、job、reservation、secondary refs和pending read
  bytes全部为0，共享mmap清理无错误，最终只读进程盘点也没有活动vLLM/SAVER进程；但server
  shutdown日志记录一次强制终止剩余owned进程及一个由`resource_tracker`清理的semaphore
  警告，因此只能确认SAVER内部状态无泄漏，不能声称OS级关机绝对无残留；
- 顶层report另暴露一个fail-closed报告缺陷：真实
  `_finalize_saver_same_boundary_diagnostic`结果没有顶层`pair_index`，但pair-isolated
  orchestrator用该字段计算`two_pairs_completed`和逐pair检查。现有隔离测试的fake finalizer
  人工补了该字段，未覆盖真实组合；这会遮蔽嵌套根因，并使未来两个pair都物理通过时仍无法
  通过顶层汇总，但不会制造假阳性。顶层`run_status`还只保留隔离检查，把真实
  `not_ssd_only_same_boundary`折叠为`two_pairs_completed, pair_runs_independent`，下次修复
  必须同时保留结构化首个失败pair和内层failure code。

失败工件保留在`/root/same-boundary-probe-d22b2a1`。`MANIFEST.sha256`的15项全部校验通过；
核心SHA为：

- `trace_pair_diagnostic.json`：
  `6f70d18da25e7a3dfc1f05e2caa2ad10109d2810b50aa1a93727af91e3f6e1ef`
- `MANIFEST.sha256`：
  `afb4cbf02835d3c654da392c9b85ddbe19e51730e763860964e59ffbadf89269`
- `run_status.json`：
  `65f19e8db96ffe3935f920aa39613bcdafc7efe0375a4b0afb7998538302322b`

本次只证明新adapter/manager门禁在真实服务中正确拒绝了不满足SSD-only前提的candidate；
没有取得SSD→GPU same-boundary因果链，也没有性能结论。下一步不得直接重跑：先局部修复
真实finalizer的`pair_index`合同和相应集成反例，再让pressure/遥测在不增加容量、pair或
seed的前提下可审计地闭合“完整目标prefix已离开CPU但仍在SSD”。完成聚焦测试与独立审计后，
仍需新的明确云端执行指令才能再运行。

### 3.15 same-boundary原生失败后的本地根因修复

2026-07-26用户要求全面检修并允许联网学习相关论文/工程实现。本轮以`ef16fc0`为起点，
没有上云、没有运行正式goodput、容量搜索、完整消融或最终矩阵，也没有修改vLLM源码、
SSD/codec/schema或allocator。reader、tester、architect和auditor承担只读定位与复核，
coder实现局部manager/adapter修复；Spark只做机械符号、路径和测试盘点，结论由高能力
Agent与主Agent复核。

根因及修复如下：

- 原生失败不是输出错误，而是generic tier-stress在`policy_mode=saver`下既不能保证target
  被CPU逐出，又可能过量消耗SSD。diagnostic-only路径现在固定`policy_mode=lru`，使用真实
  tokenizer、服务端实际发现的GPU blocks和已解析模型KV geometry，按`G + C + F`选择最短
  content-distinct displacement前缀；再以`T + C + 2F`保守上界和实际selected backed
  blocks复核SSD预算。该数学只构造前提，不能替代物理证明；该模式拒绝
  `--workload-gpu-blocks`和`--ablation`；
- manager在任何wait、receipt、CPU reservation或SSD load前，对完整prefix进行同次
  gate-time分类：GPU-local tokens、`scan.terminated`、CPU ready、pending、shared-flight、
  secondary lookup-ready和absent。只有完整prefix来自唯一secondary，且SSD receipt在同锁
  临界区覆盖全部key并取得read lease后才允许gate pass；receipt前不再把lookup-ready误称为
  resident；
- 相同scheduler callback在终态后幂等返回，不再进入上游lookup或生成次生
  `adapter_ValueError`；身份漂移以独立冲突事件fail closed，首个失败原因单调保留；
- 真实finalizer现在要求单一`expected_pair_indices`与pair isolation身份一致，并返回顶层
  `pair_index`；顶层结果和`run_status`保留首个失败pair、内层failure code、failed checks
  及两个pair runtime身份；
- owned server关停从“只等父进程”改为验证完整runner-owned process group，记录SIGTERM、
  是否升级SIGKILL、return code、stdout drain join和group absent。需要SIGKILL、drain未收敛
  或group仍存在时pair失败并停止下一pair；不手工删除Python semaphore、不通配符清
  `/dev/shm`，也不把单独的`resource_tracker`警告冒充SAVER泄漏；
- owned-server registry的register/unregister使用跨进程事务锁和唯一原子临时文件；
  cleanup只在repo/owner/PID/create-time/PGID/command digest/精确port身份完整一致后发信号，
  并按exact snapshot identity删除。leader退出不等于process group消失；损坏账本、权限失败、
  身份不明、信号失败或group仍存活都保留登记并fail closed；
- diagnostic gate通过前，CPU-ready或missing lookup返回`None`，`prepare_load`另有硬拒绝，
  防止vLLM在`on_schedule_end`前记入external tokens或提交load。raw汇总只在可信
  run/request/probe/pair envelope内把adapter、preload gate与binding conflict失败按
  `timestamp_ns`排序，保留真正首因并停止pair 1；无效请求合同不能伪造归属。

本地验证（提交后在canonical handoff绑定准确commit）：

```text
python -m pytest tests/test_saver/test_saver_bench_model_args.py -q \
  -k 'owned_server_registry or cleanup_gpu'
20 passed, 110 deselected

python -m pytest tests/test_saver/test_diagnostic_connector.py \
  tests/test_saver/test_trace_pair_diagnostic.py -q
87 passed

python -m pytest tests/test_saver/test_diagnostic_connector.py \
  tests/test_saver/test_offloading_policy.py \
  tests/test_saver/test_offloading_ssd_tier.py \
  tests/test_saver/test_trace_pair_diagnostic.py \
  tests/test_saver/test_saver_bench_model_args.py -q
385 passed

python -m pytest tests/test_saver -q
881 passed

python scripts/check_module_boundaries.py
module boundaries: passed
python scripts/check_repository_hygiene.py
repository hygiene: passed
python -m compileall -q src experiments scripts tests/test_saver
git diff --check
```

本地代码检查点为`2c50190`。独立auditor最终结论为`NO-BLOCK`，没有剩余代码级安全性或
正确性阻断。这些仍只是本地代码/合同回归，不是新的Qwen3-4B原生正例。
`d22b2a1`失败工件保留为历史失败事实；后续`c947811`原生正例见本节下方和当前唯一任务。

## 4. 未完成与已知风险

### P0：本轮物理分叉校准阻断

- 无。`db87c70`的persistence、shared-flight、partial-prefix、MLT和最小物理分叉校准均已
  闭合；这不表示本次480请求的权威payload correctness已闭合。

### P1：same-boundary correctness probe开发

状态：`c947811`的两个固定pair原生正确性资格已闭合。以下保留开发/失败脉络；仍未闭合的是
性能、策略优劣、真实crash/orphan跨重启及OS级绝对零IPC残留。其中关停日志的vLLM内部
force-kill与`resource_tracker`警告是已记录的低风险报告边界，不阻断本次正确性正例。

1. 2026-07-24已取得书面Go，但范围只限于实现并聚焦验证per-request same-boundary payload
   correctness probe。当前目标是建立带primer、GPU-resident reference、可审计压力/驱逐及
   candidate物理promotion归属的独立证据；证据不可用、失败或无法绑定
   request/key/position/token时立即停止。当前480 replay仍不能生成该权威证据，既有跨数值
   路径diagnostic不能替代该门禁。
2. 固定顺序单次校准只证明可解释物理分叉；正式pair仍需本轮probe通过且再次确认范围后补
   顺序平衡、重复和SLO边界，不能从本轮推断策略优劣。
3. 对4096及更长上下文的尾延迟风险做定点归因，不能用单次连接性校准定论。
4. ENOSPC、after-publish、load-cancel、short-write和queue saturation沿用现有安全hook；
   真实crash-phase及after-publish orphan的跨重启reconciliation补runner-owned hook或明确
   保留`unsupported/N/A`。
5. 锁定指标合同、trace版本、环境采集和跨connector公平性后，进行Go/No-Go评审。

2026-07-25继续任务的只读架构审计进一步确认：当前runner和公开
`OffloadingConnector`只在candidate进入scheduler后得到待外部查找的keys；vLLM权威
`num_computed_tokens`没有进入`ReqContext`或SAVER manager。现有SSD发布事件不能同时绑定
源request与GPU本地边界，而完整`promotion_gpu_load_completed`发生在candidate恢复完成后。
因此，按“HTTP candidate发送前即证明目标已发布、已离GPU且仍在SSD”的字面合同，当前实现
能力为`blocked/unavailable`；pair isolation只能消除跨pair SSD预算污染，不能补出GPU前置
观测。不得用candidate后的promotion、catalog、目录大小或aggregate counter替代该证明。

若后续书面同意把门禁时点定义为“candidate已进入scheduler、但SSD load/GPU transfer尚未
开始”，最小可行路径才是：diagnostic-only外部connector adapter转发直接GPU边界，
SSD在同一锁临界区产生带generation的resident receipt并取得read lease，同时每pair使用
独立server/run/SSD root。该路径需要受保护的adapter/manager/SSD只读观测改动和新的正反例
审计，不能在当前字面合同下擅自实施。

2026-07-26用户已书面允许按上述scheduler内、SSD load/GPU transfer前的时点设置门禁，并
继续局部实现、聚焦测试和独立审计。本次Go只覆盖diagnostic-only公开connector adapter、
request/pair nonce与直接GPU本地边界绑定、SSD同锁resident/read-lease receipt、
pair-isolated server/run/SSD root及其fail-closed正反例；不解冻正式goodput、容量搜索、
完整消融、最终矩阵、顺序平衡、多seed或SLO边界。

本地实现检查点为`d0ec06d`。该提交没有修改vLLM源码、codec或SSD持久化schema：

- diagnostic-only公开adapter在上游offloading lookup前绑定scheduler直接传入的GPU-local
  token边界；未标记请求保持上游路径；
- manager只对携带严格schema/run-pair nonce的candidate启用SSD-only前置门禁，并在任何
  SSD executor submit和GPU transfer前绑定request、receipt、物理key及logical position；
- SSD在同锁临界区复核进程内catalog generation/locator/checksum/slot并取得现有active-key
  read lease，receipt单次消费；queue-full、`MemoryError`、`ValueError`、取消和shutdown
  均有显式释放反例；
- 两个pair改为独立server、run ID、runtime/metrics和run-scoped SSD root；pair 0停服并
  读取raw shard验证通过后才会启动pair 1；
- raw oracle严格串联adapter、receipt、gate、transfer job、`ssd_load_complete`和
  `promotion_gpu_load_completed`，并拒绝冲突gate-failed terminal及伪造key-position映射。

稳定树组合聚焦回归为`346 passed`；module boundaries、repository hygiene、compileall和
`git diff --check`通过。独立tester复核通过；独立auditor发现并推动闭合了非
`RuntimeError` pre-enqueue lease/预算泄漏与冲突gate-failed raw false-accept，最终结论为
无剩余代码级阻断。尚未运行真实Qwen3-4B/GPU diagnostic，因此不能宣称真实GPU-local
absence、SSD→GPU因果链或服务正确性已通过，更不能形成性能结论。

2026-07-26用户明确要求原生测试后，在`c947811`的clean detached worktree只运行了一次
Qwen3-4B两pair diagnostic，没有重试。两个pair均满足primer cached tokens为0、
reference/candidate cached tokens为4096；reference与candidate输出逐pair一致。原始事件
各自形成唯一且严格递增的adapter attestation、256-key SSD receipt、preload gate、
receipt transfer、SSD load和4096-token GPU promotion链，key集合、`0..255`逻辑位置、
generation、job、request、run及pair nonce完全一致。顶层24项链检查均通过，raw JSON解析、
foreign run、binding conflict和失败terminal均为0。该事实闭合本轮same-boundary正确性资格，
但不形成性能、crash/orphan或跨重启账本reconciliation结论。

### P2：最终矩阵及以后

- 正式四项指标：KV物理命中率、平均访问延迟、有效上下文扩展、SLO约束最大goodput增幅。
- 系统开销：进程树CPU、RSS、GPU显存与利用率、进程I/O、SSD字节和迁移尾延迟。
- 多模型、不同KV geometry、不同GPU能力、多GPU/TP/PP/多KV group。
- 在线压缩接入主SSD codec边界及正确性、质量、压缩比和资源收益。
- 最终可视化、PPT、视频、答辩、AI使用和第三方归属三人共同审核。

## 5. 任务演进与当前唯一任务

本节按时间保留历史任务变化；不得把中间段落中的“当前”覆盖后续状态。权威当前任务以
§1.28和本节末段为准：ARC-LRU有界窗口v2、事件事务和source-first分析器已经完成本地
验证、两遍确定性repeat、raw cost profile及LRU/full/Belady校准比较。v2 bounded因估算
净节省低于LRU `6.682%`在calibration停止；当前唯一任务恢复为冻结工件并等待明确新任务。
heldout、原生A/B、8192及所有正式搜索/矩阵继续冻结。

本地v3、persistence fail-closed修复、`db87c70`原生合并资格、最小online/LRU校准、正式point
的same-boundary fail-closed runner合同及`4f0d647`本地probe候选均已完成。2026-07-24书面
Go只解冻可审计的per-request same-boundary correctness probe；修正资源后的唯一原生
diagnostic已因第二组没有SSD→GPU causal path而按合同停止。2026-07-25按新任务继续后，
只读审计证明pair-isolated runner仍无法在HTTP candidate发送前权威观测GPU absence。
2026-07-26用户已把门禁点书面定义为scheduler内、SSD load/GPU transfer前；本地实现、
346项组合聚焦回归、tester复核和auditor独立审计已在代码检查点`d0ec06d`闭合且不重做。
`d22b2a1`上的唯一一次原生diagnostic已经因pair 0不满足SSD-only前提而按合同停止；pair 1
没有启动。用户随后明确要求全面检修。本地已修复真实finalizer、错误归因、确定性且
SSD-budget-aware的pressure、gate-time完整prefix分类、receipt覆盖、重复callback和owned
process-group关停、registry事务/身份和失败首因归属合同，并完成聚焦、相关组合、881项
全量、静态门禁和独立`NO-BLOCK`审计。代码检查点`2c50190`与初版handoff检查点`a97f243`
已推送；本文所在tip只做推送后的状态闭合。该阶段当时的唯一任务是冻结本地证据并等待新的
明确原生Linux/GPU执行指令；仍不增加容量、pair或seed，也不启动顺序平衡、SLO边界、
正式goodput、容量搜索、完整消融或跨connector矩阵。

2026-07-26用户明确要求开始远端测试和诊断后，只解冻并完成了`c947811`上的一次Qwen3-4B
pair-isolated same-boundary diagnostic，没有重试。云端旧`5a1727a`脏树保持不动；新建
detached clean worktree`/root/proj21-same-boundary-c947811`。run前云端五文件组合为
385 passed，trace与manifest SHA分别为`30295e...`和`4dd8fe...`，真实
`Qwen2Tokenizer`复核四个固定请求均为4096 tokens。资源保持旧run的GPU 0.4、CPU 1.5 GiB、
SSD 4 GiB、MLT off。

两个固定pair的same-boundary输出、256-key/4096-token真实SSD→GPU物理因果链及逐请求归属
全部通过；runner-owned shutdown为clean且结束后无活动vLLM/SAVER、GPU compute进程或
`/dev/shm`残留。远端27项MANIFEST完整校验通过，独立tester/auditor对复制出的raw工件复核
结论为`SAME-BOUNDARY EVIDENCE ACCEPTABLE / NO RAW-CHAIN BLOCKER`。两次server shutdown
均有vLLM内部清理一个remaining process及Python `resource_tracker`回收一个semaphore的
警告，因此只能称外层runner-owned clean，不能宣称vLLM内部绝对无强杀或无泄漏。当前唯一
任务恢复为冻结本轮证据并等待用户新的明确任务；正式性能仍为No-Go。

随后用户明确要求更新项目文档并合并到`develop`。本检查点只补充已完成原生资格、报告边界
与分支同步事实，不修改代码或实验工件；提交后将`develop`以fast-forward方式推进到本文
所在tip，推送`gzy`与`develop`并切回`gzy`核对四个引用一致。同步不解冻任何正式性能实验，
当前唯一任务仍是冻结证据并等待新的明确任务。

2026-07-26用户进一步要求严格重读赛题、系统审计项目与Codex开发方式，并精简明显低价值的
单元测试。本轮没有修改生产代码或云端工件。审计结论是：透明三级数据面方向正确，工程质量
和正确性证据较强；但赛题70%的性能、系统开销和通用性权重仍缺正式证据，继续扩张proof
runner和失败枚举的边际收益已过低。详细结论见
[赛题对齐与测试精简审计](analysis/2026-07-26-contest-alignment-and-test-audit.md)。

测试精简不使用无法审计的“15%出错概率”，而按是否唯一保护比赛核心状态机、是否对应历史
真实回归、是否只是重复样例/纯转发判断。SSD、promotion、shared-flight、partial-prefix、
persistence、native fault、same-boundary和正式指标fail-closed核心测试保持不动；离线量化
排列、FTRL/Ghost getter、marker元测试、边界脚本重复负例及benchmark旧CLI/纯转发被合并或
删除。独立审计后又以表驱动方式恢复了基线禁用APC、request ID、LMCache指标、
service-gate隔离、同盘工件移动和检查器规则族等唯一合同。主集合从881项降为786项；受影响
八文件145 passed，完整新集合786 passed，最终独立只读审计为`NO-BLOCK`。当前唯一
任务再次恢复为冻结证据并等待新的书面性能Go；获得Go后先做最小固定资源的4096/8192性能与
系统开销定点，不直接启动完整矩阵。

随后用户明确否决上述786项精简结果，要求删除全部旧单元测试，并指定由
`gpt-5.6-terra/medium`从当前生产合同重新编写不超过200项的核心套件。旧29个测试文件、
786个收集项和20250行测试源码已整体退役，只保留在Git历史；没有逐文件搬运。terra-medium
新建8个核心文件、72个收集项、1248行，覆盖SSD完整块事务/restart/corruption/容量/取消、
有界executor、真实promotion完整/partial/shared-flight状态收敛、persistence rejected-load
与逐key因果token、物理external-hit指标、策略/LRU、same-boundary完整raw链和正式消费门禁、
runner基线及仓库边界。

主Agent两轮发现并退回了正例缺失、aggregate-noise弱反例和真实状态机未覆盖；独立auditor
又两次以`BLOCK`要求补齐真实async pair-isolated停止控制、partial-prefix多KV-group截断和
确定性executor同步。最终独立结论为`NO-BLOCK`，主Agent验证为`72 passed`，module boundary、
repository hygiene、compileall、关键CLI与diff检查全部通过。真实vLLM/GPU、MLT、跨进程
restart/crash/orphan、完整trace replay和正式指标矩阵仍属于原生集成资格，不伪装成单元测试。
旧测试文件名在本文前文只表示历史提交证据，当前工作树不再存在，不得据此重跑。

最新状态以§1.7为准：旧直接恢复候选继续`No-Go`且不恢复；新结构候选`e1345eb`已在
4096/1 RPS证明真实external-hit tokens提升153.35%，并在2 RPS保持与rollback等价的实际
完成吞吐，但尚未证明吞吐提升。4 RPS候选因dispatch-lag破坏arrival合同已经按条件停止，
不得引用其表面吞吐。最终审计发现的非性能路径容量clamp边界已修复，集中36项和全部87项
测试及静态门禁通过，提交和推送已完成。用户随后按§1.6书面解冻有效上下文和饱和吞吐的
最小诊断；当前本地测量/arrival候选、32项聚焦、98项完整核心回归和独立审计已经闭合，
ID envelope修复已经推送并用相同fixed-fill8复验；身份门禁通过，但资格probe因误用
`adaptive + deferred`导致所有SSD backing在无成本样本时被拒绝，物理覆盖失败并已停止。
第一阶段`all + eager`合同骨架之后的CPU完整prefix容量、诊断force-SSD和store-first
因果门禁已经本地闭合；三个受影响测试文件46项通过，tester复核及auditor
`NO-BLOCK`，代码检查点`61d79c4`与文档closeout `2c8b697`均已推送。随后唯一一次
fixed-fill8原生资格复验已按§1.6记录并失败关闭，没有重跑。用户随后按§1.7授权并已本地闭合
expected-key store barrier、vLLM正常4080 APC reference合同、真实KV geometry/SSD
preflight、exact replay v3和固定RPS无搜索诊断；120项核心测试及独立审计通过。当前唯一
任务是提交推送该测量检查点，再在clean原生环境运行一个SSD可容纳的固定working-set资格。
失败立即停止；成功才运行预锁定的极少量固定RPS点并依据端到端瓶颈选择结构优化。
正式goodput搜索、容量搜索、8192矩阵、完整消融、最终矩阵、顺序平衡和多seed仍冻结。

2026-07-27最新任务已完成§1.12预锁定的3.5 RPS单次固定A/B。current与256-token
candidate均为clean`0e25171`、同trace/资源/arrival/SLO，全部真实性门禁通过。candidate
真实SSD→GPU token提高24.62%、物理移动下降17.94%、movement amplification下降34.15%，
但raw/steady吞吐分别下降0.0816%/0.0741%，SLO-goodput没有变化，未达到进入热路径实现的
预锁定收益门槛。当前唯一任务恢复为冻结工件和No-Go结论，等待用户针对下一条结构候选的
书面Go；不修改默认probation，不增加rate/seed，不运行正式goodput、容量搜索、8192、完整
消融、顺序平衡或最终矩阵。

用户随后已按§1.14书面解冻唯一8 RPS固定A/B。当前唯一任务是先提交推送该实验合同，在新的
detached clean worktree运行current一次；current真实性门禁通过且点具有饱和信息后，才运行
candidate一次。任一停止条件触发即冻结工件，不换rate、不重跑、不进入热代码实现。

§1.15的8 RPS current/candidate现已各完成一次并严格判定frontier缩窄路线`No-Go`。当前
唯一任务恢复为冻结原始工件、默认1024和本轮结论，完成独立审计与文档检查点；之后等待
新的结构优化方向，不追加rate、阈值或条件分支。

2026-07-28在线策略执行数据面shadow实现已在`96e3928`闭合；completion-poll生命周期修复
在`85e4f8f`完成本地回归与独立审计，并由`7a468c4`书面解冻唯一一次原生复验。复验的
snapshot-only协议、身份、trace、arrival、输出、资源和cleanup runner门禁有效。原point
把late路线错报为0的bounded request-ID consumer缺陷已经本地修复；不可变raw纠正重算的
最大保守上界为0.7512%，仍严格判定`No-Go`。本点没有可归属SSD→GPU完成，
不得声明SSD命中或性能收益。当前唯一任务是冻结§1.18工件和结论，等待新的明确任务；
不得重跑本点或实现四个候选。

用户随后明确要求继续下一步。§1.19已经从不可变raw和当前调用链锁定新的数据层问题：
GPU/APC在SSD flight期间或完成后覆盖selected prefix时，旧plan仍持有owner/pin直到
request finish。单KV、明确terminal/cutoff、scheduler-step首lookup三重门控的及时取消
候选已在`56ac237`完成；30项lifecycle、8项聚焦、静态门禁、tester与最终auditor
`PASS / NO-BLOCK`。其后唯一云端运行因主Agent漏传`--saver-promotion-shadow`而以
summary metrics启动；通用请求、arrival、输出和资源有效，但本节要求的funnel无效且
shadow未被请求。按单次运行停止条件不重跑、不把表面约2% goodput变化作claim，也不改
runner来掩盖调用错误。当前唯一任务恢复为冻结该`invalid/no-claim`工件和未资格候选，
等待新的明确数据层任务；正式search与矩阵仍冻结。

用户随后授权一次正确补跑。`9d3dd59`原生点的专用shadow/funnel全部有效，唯一
supersession把一个plan局部缩短约0.469秒，但4 plans/3 flights/3 CPU commits/0 GPU
complete及7个late allocation事件不变；raw/steady吞吐和goodput均约下降0.06%，TTFT与
CPU也未改善，最大保守headroom仍仅0.7511%。因此本路线已形成有效`No-Go`，不得第三次
运行或继续微调；当前唯一任务是冻结工件并等待新的结构性数据层方向。

§1.20授权已由§1.21完整闭合：`origin/ljx-policy=732ab7f`已合入并推送
`gzy=6e23d96`，唯一锁定的Qwen3-4B、480×4096、1 RPS online/LRU connectivity已形成
可解释逐key物理分叉，但online少恢复112个SSD→GPU physical-completed tokens、延迟更差
且没有可解释吞吐收益。当前严格No-Go；同时正式promotion funnel缺逐key source attribution，
per-request same-boundary payload oracle不可用，跨策略有30个输出digest差异，不能声明
正式物理因果资格或输出等价。当前唯一任务恢复为冻结该工件和证据，等待新的明确任务；
不得自动重试、调参、增加rate/seed、做顺序平衡、8192、正式goodput、容量搜索、完整消融
或最终矩阵。

§1.23已取代上述冻结状态。§1.22的历史34块对账、逐request source attribution、
物理/逻辑双账、只改变ghost observation/recall age的专用A→B编排、默认热路径隔离及
1 RPS锁定已提交为`db4ba68`；132项聚焦、199项收集、静态门禁、独立tester和最终auditor
均通过。当前唯一任务是完成本轮文档提交，把本地`develop`快进到`gzy`后切回`gzy`；
不推送、不上云。后续只有收到明确任务才运行两个锁定的1 RPS online diagnostic点。
任一point的commit/dirty、trace/tokenizer/arrival/request/response、资源、完整promotion
funnel或external source attribution失败立即停止；不得手工单跑B。正式goodput、
有效上下文搜索、容量、8192、rate/seed/order、完整消融和最终矩阵继续冻结。

2026-07-29又完成ljx策略新路线的只读代码、工件和论文审计，详细结论见
[ljx策略新路线审计](analysis/2026-07-29-ljx-policy-route-audit.md)。结论为有条件采纳：
先建立策略无关、连续prefix感知且可逐决策重现LRU/current的离线访问流，再比较
LRU、ARC、当前SAVER、精确SIEVE、Belady上界和LHD-inspired value density。
W-TinyLFU因同时改变admission语义必须独立；completion=0只能作为隔离消融；
expert mixer须等专家互补regret证据。该审计没有修改生产默认、没有运行云端或产生新性能
证据，正式性能继续No-Go。提交推送本报告后，当前唯一任务恢复为等待明确实现任务；
未经新Go不启动阶段0实现或原生A/B，既有ghost-clock诊断也不因本报告自动执行。

用户随后已明确Go并要求实施阶段0。§1.24本地实现、两个受影响测试文件`103 passed`、
最终全核心`200 passed`、compileall、module boundaries、repository hygiene和
`git diff --check`均已通过独立tester复核，结论`NO-BLOCK`；最终独立只读auditor也已
覆盖访问/oracle、回放、原生decision→applied和raw source/flight对账并给出
`NO-BLOCK`。实现检查点已提交并推送为`72a8230`。当前唯一任务是等待下一次书面Go；
不得因
Stage 0本地通过而直接上云、实现新生产策略或运行正式性能。

2026-07-31用户明确要求实施下一阶段改进计划。§1.25所列Stage 1合同、heldout、离线
adapter、连续prefix/net评估和native snapshot/reference replay已提交为`b796456`，
且主流程相关`103 passed`、全核心严格`200 passed`、静态门禁和独立tester/auditor通过。
实现检查点`b796456`和状态检查点`3713b70`均已推送到`origin/gzy`；用户尚未授权实验。
当前唯一任务是冻结证据并等待明确指令；不上云、不物化Qwen工件、不实现新生产策略。
即使后续解冻，也必须按calibration→heldout→native reference
的顺序闭合门禁，不能从本地单元测试直接跳到原生A/B。

2026-08-02用户明确要求接手并实施ARC full/bounded审计改进。§1.26所列
`arc-lru-window.v2`、反馈/fallback事务和source-first窗口工件已提交为`10abfc6`，全套
200项与静态门禁通过，独立architect/tester/design均为`NO-BLOCK`。四个本地检查点最终
收口至`02831a5`并已推送。2026-08-03按用户书面Go完成§1.27两遍canonical bounded v2
repeat：semantic SHA一致、fallback为0且source重算闭合；命中与旧v1 bounded相同，无命中
收益。用户随后继续解冻§1.28成本校准：同一身份下LRU、v2 bounded/full和bounded Belady
均两遍确定，v2 bounded命中微升但净节省低LRU `6.682%`，故calibration No-Go。当前唯一
任务恢复为冻结证据并等待明确新任务；不能跳到heldout或原生A/B。

云端原工作树仍在`5a1727a`且有未知修改，未覆盖；最新有效No-Go clean worktree和工件为
`/root/proj21-policy-6e23d96`与
`/root/autodl-tmp/proj21-policy-pair-6e23d96-r1/`；上一APC No-Go worktree和工件为
`/root/proj21-apc-shadow-9d3dd59`与
`/root/autodl-tmp/proj21-apc-shadow-9d3dd59-r8/`；此前漏参工件为
`/root/proj21-apc-d9a33b1`与
`/root/autodl-tmp/proj21-apc-supersession-d9a33b1-r8/`；上一基线shadow clean
worktree和工件为`/root/proj21-poll-shadow-7a468c4`与
`/root/autodl-tmp/proj21-poll-shadow-7a468c4-r8/`。8 RPS固定A/B clean worktree为
`/root/proj21-frontier8-9b1b9bd`，上一3.5 RPS fixed A/B worktree为
`/root/proj21-frontier-0e25171`，更早性能与same-boundary worktree分别为
`/root/proj21-structural-e1345eb`和
`/root/proj21-same-boundary-c947811`。本次正例工件为
`/root/autodl-tmp/same-boundary-probe-c947811`；三次历史失败工件分别为
`/root/same-boundary-probe-581a7b8`、`/root/same-boundary-probe-1b2af61`和
`/root/same-boundary-probe-d22b2a1`。结束后数据盘约余24 GiB、root overlay约余12 GiB，
没有活动vLLM/SAVER进程。既有原生资格
工件与汇总位于
`/root/autodl-tmp/proj21-evidence/persistence-v3-db87c70-20260724-184259/`及root上的
shared/partial/MLT run-scoped目录；低压力trace和策略配对位于
`/root/proj21-v3-low-pressure-db87c70/`和`/root/proj21-policy-pair-v3-db87c70/`。

## 6. 暂停项与停止条件

same-boundary correctness probe已经闭合。新数据层候选`e1345eb`的4096/1 RPS命中收益和
2 RPS吞吐等价证据已经闭合；旧4 RPS点因arrival失败永久作废。arrival v2和逐请求capacity
oracle本地候选已通过32项聚焦和98项完整核心测试及独立审计，但尚未取得原生事件形态
资格。§1.6只
新解冻测量链审计、
局部修复和极少量有效上下文/饱和区间固定诊断；正式跨connector矩阵、正式goodput搜索、
容量搜索、完整消融和比赛最终结论仍冻结。

立即停止当前实验并保留工件的条件：

- 请求ID、trace SHA、arrival、tokenizer/LCP、输出正确性、资源或配对合同失败；
- persistence gate的run identity/commit/dirty、物理因果链、fail-closed断言或
  ledger/index/file reconciliation任一失败；
- 30秒promotion stall复发或资源/引用未释放；
- 两种策略的数据面、资源、trace或SLO不一致；
- LRU出现Ghost/在线学习事件；
- 没有物理外部恢复却被写成SAVER性能点；
- capacity覆盖短缺没有最终lookup终态和`all_tiers_source_absent`原因却被写成容量耗尽；
- 仍只有策略权重差异，没有可解释的物理选择差异。

## 7. 分工

| 负责人 | 当前职责 |
|---|---|
| gzy | policy replay核心合同/CLI/工件、heldout、native snapshot、数据面与vLLM集成、正式门禁和最终审计 |
| ljx | 只迭代`experiments/policy_replay/policies.py`中的离线策略adapter；不得修改核心回放、生产默认策略或SSD/allocator/ref/async状态 |
| sql | 在线压缩、实验统计与可视化；压缩只从主SSD codec边界接入 |
| 三人共同 | 最终实验采信、PPT、视频、文档、答辩、AI披露和第三方归属 |

## 8. 证据地图

- 当前原生资格：[2026-07-24-native-closeout-qualification.md](analysis/2026-07-24-native-closeout-qualification.md)
- promotion与策略配对：[2026-07-24-promotion-native-and-policy-pair.md](analysis/2026-07-24-promotion-native-and-policy-pair.md)
- 当前阶段总结：[004-main-dataplane-closeout.md](progress/004-main-dataplane-closeout.md)
- 策略Stage 1总结：[005-policy-replay-stage1.md](progress/005-policy-replay-stage1.md)
- 策略Stage 1详细实现：[2026-07-31-policy-stage1-implementation.md](analysis/2026-07-31-policy-stage1-implementation.md)
- ARC-LRU v2实现：[2026-08-02-arc-lru-window-v2.md](analysis/2026-08-02-arc-lru-window-v2.md)
- ARC-LRU v2云端复验：[2026-08-03-arc-lru-window-v2-cloud-repeat.md](analysis/2026-08-03-arc-lru-window-v2-cloud-repeat.md)
- 历史证据状态：[historical-evidence-index.md](analysis/historical-evidence-index.md)
- 当前执行交接：[2026-07-24-repository-closeout.md](../handoff/gzy/2026-07-24-repository-closeout.md)
