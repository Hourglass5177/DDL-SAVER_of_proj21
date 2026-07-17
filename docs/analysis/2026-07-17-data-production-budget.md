# 请求级数据生产预算与前后台I/O治理

## 结论

本轮针对4096并发点中“恢复正确但数据生产成本拖垮吞吐”的P0问题，完成了请求/prefix级
CPU store与SSD backing两级准入、canonical内容sticky有界升级，以及后台D2H/SSD write
预算治理。整改后的原生Linux单点显示方向有效，但长上下文SLO仍未达标：

- 4096固定2 RPS诊断相对整改前同trace点，请求吞吐由1.299升至1.692 RPS，约提高30%；
- goodput由0.081升至0.344 RPS，约为原来的4.2倍，SLO率由6.25%升至20.31%；
- GPU→CPU保存由11116 blocks / 26.23 GB降至660 blocks / 1.56 GB，字节减少约94%；
- mean/p95 TTFT由8504/12063 ms降至3093/6818 ms；
- 4096仍未满足既定TTFT/E2E SLO和2 RPS到达率，不能宣称长上下文性能问题解决；
- 最终clean commit的2048诊断为1.946 RPS、100% SLO率，和最近同配置历史LMCache-cpu
  1.942 RPS接近，但二者不是同一最终commit的重复配对结果，只能说明短板已接近而非正式
  不劣结论。

严格功能配置和性能配置已明确分离。`store_admission_mode=all`继续证明真实
GPU→CPU→SSD→CPU→GPU和MLT双向恢复；`adaptive`允许CPU足以承载有价值prefix时避免
无收益SSD I/O。后者仍须有physical external-hit token及本轮GPU→CPU保存或真实SSD
promotion，但不能在没有demote/promote时写成完整三级往返性能。

## 阅读与审计范围

行动前重新阅读了本地`AGENTS.md`/`CLAUDE.md`、`README.md`、
`docs/repository-layout.md`、`docs/design.md`、`docs/reproduction.md`、
`docs/contest/比赛摘要.md`、`docs/advanced_plan.md`、最新progress与handoff、
`experiments/EXPERIMENT_GUIDE.md`、`experiments/BENCHMARK_PITFALLS.md`和
`docs/policy-contract.md`。源码重点审计了OffloadingSpec、policy coordinator、primary/tiering
manager、SSD tier、metrics、runtime admission/policy engine、runner和正式四指标编排器，
并逐项核对相关单测。

## 根因

上一阶段已解决完整prefix原子预留、有界多owner和真实重算成本输入，但4096点仍出现
11116 blocks D2H、3629 blocks demote和142批SSD store。主要根因不是单一拷贝内核，而是
数据生产决策粒度和前后台调度：

1. 首次长prefix逐block接纳，尚无真实复用证据就生产大量CPU副本；
2. CPU admission和SSD backing语义耦合，第二个owner可能一次解锁剩余完整prefix；
3. 多KV group共享内容位置未统一，逻辑预算可能按物理group重复计算；
4. backing成本未按一个请求的全部物理KV group blocks聚合，store/load成本被低估；
5. 后台deferred write可与前台promotion、SSD read和活跃请求竞争CPU、内存带宽和I/O；
6. 正式编排器把“每个性能点必须发生SSD往返”与“独立三级功能资格”混为一谈，使策略
   即使正确避免慢SSD也被误判失败。

## 实现

### 两级准入与真实成本

`SAVERAdmissionPolicy`现在分离`store`和`backing`：

- adaptive首个owner只接纳一个有界窗口，默认16个逻辑block，通常为256 tokens；
- 每增加一个真实owner只扩展一个等长窗口，不一次解锁整个prefix；
- SSD backing至少需要第二个真实owner，并满足“聚合store + 未来load + margin小于同prefix
  重算成本”，或在成本尚不可用时已有真实CPU reuse；
- `ssd_store_cost_us`和`load_cost_us`只来自成功物理job，未知值保持`None`；
- `pressure_demote_store`在adaptive路径关闭，CPU压力不能借SSD存在隐式绕过CPU准入。

### Canonical sticky升级

coordinator按canonical内容维护跨KV group身份和owner集合。token位置、owner数和probation
预算不按group重复；物理成本仍按真实group block数聚合。sticky状态最多发生两次单调升级：

1. reject到CPU admission；
2. CPU admission到SSD backing。

已接受决策不降级，未进入本owner窗口的reject也不会因重复回调抖动。内容到group key的
映射改为直接索引，避免热路径反复扫描全部状态。

### 前后台预算

deferred backing新增三类硬预算：

- 只要存在promotion或待处理SSD read，不启动新的background write；
- 同时在飞background write job默认最多1个；
- 非urgent write默认要求活跃前台请求数为0，超预算只延后，不改变resident和命中状态。

CPU逐出所需urgent backing仍可解锁安全replacement，但继续服从读优先和在飞write上限。
defer遥测只在原因发生变化时记录，避免高频scheduler回调本身制造日志开销。

### 配置、遥测和benchmark合同

runner与正式编排器统一暴露：

- `--saver-store-admission-mode adaptive|all`；
- `--saver-store-probation-tokens`；
- `--saver-backing-max-active-requests`；
- `--saver-backing-max-inflight-jobs`。

run性能默认`adaptive`；显式restart/eager以及
`--require-offload-roundtrip`/`--require-mlt-roundtrip`强制`all`。指标汇总新增backing准入
原因、sticky升级、background defer原因及实际预算配置。

正式goodput性能点现在要求physical external-hit token非零，并同时存在本轮`save_count`
或SSD `promote_count`；restart专项允许复用上一服务已发布的payload。编排器单独输出
`saver_physical_reuse.reuse_tier`与`ssd_roundtrip_exercised`。独立SAVER资格门禁仍要求
`functional_evidence_gate`通过，且SSD load与CPU→GPU事件非零；没有降低三级正确性门槛。

## 验证

### 本地与WSL

- 最终代码本地：`python -m pytest tests/test_saver -q`，335 passed；
- 最终clean commit云端编排器聚焦测试：27 passed；
- WSL Qwen3-1.7B smoke：5/5 exact、零错误；adaptive接纳40、首请求窗口拒绝69；
- WSL safe-copy只证明回归，不作为原生三级或MLT性能证据。

### 原生严格功能门禁

clean detached `e6b1cda`，本次实际环境为RTX 4090 24 GiB、约90 GiB有效RAM、XFS SSD、
vLLM 0.23.0和Qwen3-4B固定本地revision。`tier_stress`使用2048 context、0.25 GiB CPU、
2 GiB SSD、MLT auto并要求双向MLT；门禁自动切换`store_admission_mode=all`。

结果为18/18、零错误、exact，MLT双向生效，demote/promote为881/8，physical external-hit
128 tokens，SSD物理read/write为18.9 MB/2.08 GB。云端clean全量单测为330 passed。该运行
证明功能资格，不用于吞吐比较。

### 原生4096固定2 RPS诊断

共同配置为Qwen3-4B、64 prompts、4 warmups、16 prefixes、Poisson 2 RPS、max concurrency
16、CPU 2 GiB、SSD 8 GiB、MLT auto和同context实测重算画像。均为单次诊断，不是正式
重复矩阵。

| 版本/窗口 | 吞吐RPS | goodput RPS | SLO率 | mean/p95 TTFT ms | D2H blocks/GB | demote/promote | external tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| `b1eaaa7`整改前 | 1.299 | 0.081 | 6.25% | 8504 / 12063 | 11116 / 26.23 | 3629 / 119 | 28432 |
| `e6b1cda`默认256 | 1.692 | 0.344 | 20.31% | 3093 / 6818 | 660 / 1.56 | 0 / 0 | 17664 |
| `d57d70d`诊断384 | 1.714 | 0.375 | 21.88% | 2804 / 6195 | 746 / 1.76 | 0 / 0 | 17280 |
| `d57d70d`诊断512 | 1.661 | 0.260 | 15.63% | 3301 / 6849 | 804 / 1.90 | 28 / 0 | 22528 |

384在单次样本中最好，512已经回退；样本不足以把默认值从256改为384，因此当前保留256。
这些adaptive点的external恢复来自CPU，不构成SSD性能结论。4096仍未跟上2 RPS且尾延迟
超标，下一步不能直接运行全矩阵或宣称长板扩大完成。

### 原生2048诊断

最终clean `8ae796e`的2048点完成64/64、零错误，吞吐和goodput均为1.946 RPS，SLO率
100%，mean/p95 TTFT为219/314 ms，mean/p95 E2E为1124/1396 ms；有663次GPU→CPU保存、
1.56 GB D2H和14592 physical external-hit tokens，demote/promote均为0。编排器将其正确标为
`reuse_tier=cpu`、`ssd_roundtrip_exercised=false`并通过性能点门禁。它是有效CPU外部复用
性能点，不是三级性能点；仍需最终commit的LMCache-cpu配对重复后才能形成正式不劣结论。

## 当前边界与下一步

已解决的是无界数据生产、SSD backing过早承诺和前后台写竞争的主要机制问题，不是全部性能
问题。当前状态：

1. 数据层接口、失败语义和严格三级正确性稳定，可继续支撑策略层开发；
2. 最终2048 SAVER单点已接近历史LMCache-cpu，但需同commit配对重复确认；
3. 4096虽然显著改善，仍受CPU external工作集、prefill/传输竞争和尾延迟约束；
4. adaptive性能点可能合理停留在CPU层；三级容量收益和三级goodput必须另设CPU不足的测点；
5. 下一轮只跑两个高信息量实验：最终commit 2048配对重复，以及4096的256/384重复确认；
6. 若4096重复仍超标，优先做D2H批处理/调度和CPU工作集目标控制，不扩大window或强制SSD；
7. 多GPU、多模型、TP/PP、压缩和完整消融仍不在本轮证据范围内。

## 工件

原生工件ID为`admission-e6b1cda/function`、`admission-e6b1cda/ctx4096`、
`admission-d57d70d/ctx4096-p384`、`admission-d57d70d/ctx4096-p512`和
`admission-8dee815/ctx2048`，最终2048复验为`admission-8ae796e/ctx2048`。后者manifest
共15项，SHA256为`a3c6c45bdbacb2e318013285a1fcfccb6f59ff46696f45471bf20d5b29a10602`。
目录只保留日志、结构化结果和manifest；可重建SSD payload已由
runner按point归属清理。每个工件的`command.json`/point command、`environment.json`、
raw metrics和结果JSON共同定义实际运行，本文不把本次设备型号硬编码为未来配置。
