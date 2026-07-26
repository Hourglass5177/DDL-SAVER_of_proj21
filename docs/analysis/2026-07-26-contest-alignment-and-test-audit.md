# 赛题对齐、开发反思与测试精简审计

## 结论

审计基线为`5576991`，分支`gzy`，行动前工作树干净。项目方向没有根本偏离
proj21：当前唯一主路径确实通过vLLM公开接口实现GPU、CPU、SSD三级完整KV block管理，并已
闭合单GPU Qwen3-4B下的物理恢复、持久化、并发、partial-prefix和same-boundary正确性资格。

但资源投入已经失衡。赛题权重中性能提升占30%、系统开销占20%、通用性占20%；当前最强证据
集中在工程质量和正确性，正式四项性能、系统开销、多模型/多硬件通用性仍没有可提交结论。
继续扩大proof runner、失败枚举或单元测试数量的边际收益已经明显低于取得第一组严格、可复核
的比赛性能数据。

## 赛题逐项对照

| 赛题倾向 | 当前实现 | 当前缺口 |
|---|---|---|
| KV缓存感知 | 使用canonical内容key、token位置、完整prefix、模型KV geometry、reuse/recency/owner/pressure信号 | 主路径以完整block覆盖全部层和KV heads，没有利用“不同层、不同头访问频率不同”的细粒度差异 |
| 自适应迁移 | sticky admission、Ghost反馈、乘法权重、成本/压力门禁和确定性LRU对照 | 只证明学习链活动和一次物理分叉；没有证明online优于LRU，APC同请求覆盖信号仍不可用 |
| 透明集成 | 不修改vLLM源码，只使用公开OffloadingConnector/Spec | 只资格化vLLM；HuggingFace、TensorRT-LLM、其他引擎没有adapter或运行证据 |
| 四项指标 | runner和scorecard已实现物理命中率、迁移/请求延迟、有效工作集扩展和SLO goodput合同 | 没有正式数值、配对边界或最终矩阵；“可采集”不能当成绩 |
| 长上下文 | 数据面设计支持完整prefix和容量压力 | 当前原生资格为4096 tokens；赛题描述强调8192及更长，尚无对应证据 |
| 异构硬件 | 当前只在CPU内存与NVIDIA CUDA单卡路径取得资格 | CPU厂商组合、AMD GPU、国产硬件、多GPU/TP/PP、多KV group均未资格化 |
| 系统开销 | schema可采集CPU、RSS、GPU、I/O、SSD bytes和迁移尾延迟 | 没有正式请求窗口数据；CPU-primary、完整块双跳和identity codec的实际代价仍未定量 |

## 数据层现状

### 已经完成且不应重做

- CPU canonical primary与SSD secondary的所有权分离；
- `run` slab与`restart`强持久布局分离；
- namespace、checksum、原子发布、staged all-or-nothing load；
- 有界读写队列、bytes、owner、reservation、shared flight和后台写预算；
- short-write、ENOSPC、queue saturation、load cancel、corruption和restart门禁；
- prefix预留、partial-prefix、30秒promotion阻塞修复；
- 两个固定pair的Qwen3-4B same-boundary真实SSD→GPU因果链和输出正确性。

### 对比赛最重要的剩余短板

1. **没有正式性能证据。** 这是当前最大风险，不是再缺几个正确性反例。
2. **默认传输没有已证实快路径。** 最近原生资格中MLT相对native为1.469至1.527倍，`auto`
   正确回退native；正确但没有性能优势。
3. **数据路径天然较重。** 当前CPU primary、完整块SSD和identity codec意味着GPU→CPU、
   CPU→SSD、SSD→CPU、CPU→GPU双跳、全层全头payload和较高内存/带宽压力。它可能换来容量，
   但尚未证明代价换来了goodput或有效工作集收益。
4. **只验证4096/单模型/单卡。** 与赛题的8192+和20%通用性权重不匹配。
5. **策略归属仍不完整。** eviction victim没有稳定request ID；aggregate external token没有
   逐key来源，正式结论仍需使用物理完成事件和严格窗口。
6. **真实crash/orphan仍为N/A。** 没有runner-owned跨重启注入hook，不能用普通账本对账替代。
7. **runner过大。** `src/runtime/saver_bench.py`约7500行，
   `experiments/run_competition_metrics.py`约3000行。继续叠加特殊诊断会提高维护风险，不直接
   增加比赛得分。

## Codex开发反思

此前对假命中、损坏发布、引用泄漏、30秒stall、指标错归属和same-boundary假阳性的严格审计
是必要的；这些问题会直接使全部性能结论失效，不能称为无用工作。

过度之处在于正确性资格闭合后仍持续扩展proof infrastructure：same-boundary阶段在
`saver_bench.py`和配套测试中增加了数千行代码，current-status与handoff也长期追加失败脉络。
这些工作提高了证据可信度，但对性能、系统开销和通用性三个高权重维度没有直接贡献。

后续原则：

- 冻结已闭合的proof runner，不新增pair、seed、失败排列或报告字段；
- 只在真实失败能改变比赛结论时增加测试；
- 先取得一组严格的4096/8192最小配对性能与开销数据，再根据profile修数据路径；
- 没有测量证据，不引入direct GPU-SSD、细粒度layer/head或新connector大改；
- 动态文档只保留当前结论，详细事故留Git历史和本报告，不继续无限追加。

## 测试套件重建

上一检查点把881项精简到786项，但用户明确否决该结果，并要求删除全部旧单元测试后由
`gpt-5.6-terra/medium`从当前生产合同重写，硬上限为200项。因此旧29个文件、786个收集项和
20250行源码已整体退役，只在Git历史保留；没有把旧测试机械改名或逐项搬入新文件。

新套件为8个文件、72项、1248行，保留的核心合同是：

- SSD完整块事务、run/restart、namespace、checksum、容量、写故障、取消和多块staged load；
- executor有界队列、load优先和取消，使用两个worker屏障重复30次，不依赖sleep竞态；
- promotion真实`_reserve_scan`完整prefix、partial多KV-group截断、shared-flight成功/失败，
  并验证owner、reservation、pin、job和transfer状态收敛；
- persistence run1/run2任何rejected-load均fail-closed，run3只接受未损坏key的逐key
  SSD→GPU causal tokens，同时保留正例和账本/index/file对账；
- external lookup与真实物理external hit分离，resource-skipped不冒充命中；
- PolicySignals/SAVERDecision、显式反馈、LRU禁学习和Ghost/FTRL最小更新链；
- same-boundary完整raw事件正链、8类身份/顺序篡改、正式消费门禁及真实async
  pair-isolated runner在pair 0失败后停止；
- identity codec、runner基线、artifact SHA、module boundary和repository hygiene。

terra-medium初稿只有27项；主Agent两轮退回弱断言和状态机缺口，独立auditor又两次给出
`BLOCK`。补齐真实async runner、partial-prefix状态机和确定性executor后，最终独立审计为
`NO-BLOCK`，主Agent执行`72 passed`及全部静态门禁。生产代码、实验runner和云端工件均未改。

真实vLLM/GPU恢复、MLT/native CPU ops、跨进程restart/crash/orphan、完整trace replay和正式
矩阵刻意留在原生集成资格，不以mock单测冒充。相对用户否决的786项，收集数减少714项
（90.8%）；相对最初881项减少809项（91.8%）。

## 后续优先级

1. 先同步稳定文档，明确same-boundary已通过而正式性能仍No-Go。
2. 获得新的书面Go后，只做最小固定资源、固定trace、固定SLO的4096/8192性能与系统开销
   定点，不直接启动完整矩阵。
3. 用profile决定是否优先减少CPU/SSD写放大、优化native transfer、调整batch/queue，或缩小
   无收益backing；不得靠放宽正确性门禁换速度。
4. 取得明确结构性收益后，再补一个非默认模型或能力受限环境，覆盖通用性。
5. online/LRU仍无稳定收益时，不扩大seed；返回策略或trace设计。

正式goodput、容量搜索、完整消融和最终矩阵仍需新的书面Go。
