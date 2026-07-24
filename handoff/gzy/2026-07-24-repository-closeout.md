# 2026-07-24 仓库收尾交接

## Scope

- 目标分支：`gzy`
- 本轮文档整理前HEAD：`0aa8f6bee705b2f534d232ab06a4a1d6a71fb141`
- 数据面基础资格：`f5c3ea7d773dd5bdf40cd13fa67dc63a7ecf389d`
- promotion修复：`a30b155428d9459b7079d3c581e7cb80f4db13ae`
- promotion原生复验：`7b2dcd3804bb0b796c3706af52d0b40865e080c3`
- 策略配对runner与原生配对：`c0c57cecb258e56d646e275c235133315e4af5ac`
- 动态状态：[`docs/current-status.md`](../../docs/current-status.md)
- 状态：正式性能No-Go；最终矩阵、goodput、容量和完整消融冻结
- 文档收敛提交：本文件所在提交；代码与运行证据基线仍为`0aa8f6b`及上列分层提交
- 场景trace v3本地代码候选：`15e6b3b`；正式性能仍No-Go

## 已完成且禁止重复

1. 旧connector、payload、catalog/movement和独立storage第二套主数据面已经退休。
2. 模块边界、repository hygiene、identity codec、prefix级准入、容量预留、shared flight、
   有界owner、SSD写预算和安全故障hook已落地。
3. `f5c3ea7`已完成原生short-write、queue saturation、native-copy三级恢复和MLT分类：
   `auto`当次MLT/native=1.527，正确回退native；`on`严格双向功能通过。
4. 30秒promotion固定等待已在原失败trace闭合，不重跑同配置：
   480/480、最大dispatch lag 2.392 ms、queue p95 1.198 ms、demote/promote 342/561、
   physical external-hit 9680 tokens、57/57 reservation释放。
5. `c0c57ce`在线策略/LRU同数据面配对已完成：
   两点均480/480、零错误、SLO 1.0；物理迁移和命中相同；online有281次学习更新，LRU为0。
   这不证明online优于LRU。
6. 本地与原生Linux完整测试在`c0c57ce`均为`720 passed`。纯文档变化不重跑该全套。
7. 文档已收敛为一个动态状态页、四份阶段报告、一份历史证据索引和一个canonical handoff；
   被吸收的27份progress、19份analysis和33份旧handoff已从活跃树删除，逐字内容仍在Git历史。
8. 本地`AGENTS.md`/`CLAUDE.md`已恢复为完全一致内容并由`.gitignore`排除，SHA256均为
   `ce0962ea93f4b26fa23549e0667af0a5bed00afecbdd7c7cfcde9e6425cf10a7`；不会进入提交。

## 文档整理验证

```text
Markdown相对链接：118 files（含本地AGENTS/CLAUDE），0 broken
python scripts/check_module_boundaries.py：passed
python scripts/check_repository_hygiene.py：passed
README列出的5个主要runner `--help`：passed
git diff --check：passed
```

本轮只有文档、索引和历史副本清理，没有修改源码或测试，因此没有重复运行已经在`c0c57ce`
通过的720项全量测试。

## 当前真实限制

- 原生证据按commit分散，不能写成当前最终候选已完成所有功能资格。
- `f5c3ea7`对SSD/codec有较大变更，当前候选缺同提交restart/corruption三运行及
  事件/索引/文件账本对账。
- `a30b155`修改promotion生命周期，后续只有原失败长trace普通恢复复验；dedicated
  shared-flight、partial-prefix和MLT strict尚未在最终候选合并闭环。
- ENOSPC、after-publish、load-cancel、short-write和queue saturation已有安全hook；真实
  crash-phase及after-publish orphan的跨重启reconciliation缺runner-owned hook，报告
  `unsupported/N/A`。
- v2 trace身份、LCP、arrival和资源合同可用，但六场景共享A→B→A，只保留历史兼容。
- 当前工作树新增v3六场景状态机、层级prefix/eligible LCP证据、分段arrival和
  scenario/state级策略/物理promotion归属；本地合同完成不等于云端物理分叉。
- 首次online/LRU低压力配对只有学习事件差异，没有物理选择或收益差异。
- 没有正式性能、上下文扩展、吞吐增幅、在线压缩、多模型或多拓扑结论。

## 原生工件

promotion与策略配对：

```text
/root/autodl-tmp/proj21-evidence/promotion-rerun-7b2dcd3-20260724-144316/
MANIFEST.sha256：47项
manifest文件SHA256：
3c8c7fb194ae88036de9a541614548f9fd14a98b2d06c5898f860359f57628a6
```

`f5c3ea7`资格工件与SHA见
[`docs/analysis/2026-07-24-native-closeout-qualification.md`](../../docs/analysis/2026-07-24-native-closeout-qualification.md)。
云端原工作树曾存在未知脏修改；历史原生运行使用detached clean worktree，禁止覆盖原工作树。

## 场景trace v3本地检查点

实现范围：

- `src/runtime/adaptive_trace.py`：v1/v2兼容不变，新增v3 schema和generator v7；
- 六场景分别建模文档迁移、严格增长会话turn、工具分支/重试、repository目录层级、
  public-parent/private-member多租户以及分段到达的冷热迁移；
- 逐请求保存state、reuse intent、family/parent、session/tenant、pressure/arrival，以及与
  此前同family内容的最大token-ID LCP、来源request ID和SHA；
- manifest保存prefix lineage、state machine、working-set逻辑单位和arrival segments；
- `adaptive_metrics.py`新增scenario/state/reuse intent汇总；成功
  `promotion_gpu_load_completed`按真实`tokens`计入独立物理完成归属，不再冒充策略action。
- 独立审计的六项阻断已修复：catalog文本/SHA/prompt绑定、state/pressure fail-closed、
  conversation父先子后、Agent failed→retry严格扩展、去标签拓扑去同构以及promotion
  物理/策略门禁分离。

验证：

```text
python -m pytest \
  tests/test_saver/test_adaptive_trace.py \
  tests/test_saver/test_competition_metrics.py \
  tests/test_saver/test_competition_connectivity.py \
  tests/test_saver/test_exact_trace_replay.py \
  tests/test_saver/test_trace_replay_dispatch.py \
  tests/test_saver/test_trace_pair_diagnostic.py -q
175 passed

python -m pytest tests/test_saver -q
740 passed

python scripts/check_module_boundaries.py
module boundaries: passed

python scripts/check_repository_hygiene.py
repository hygiene: passed

python -m compileall -q src experiments scripts tests/test_saver
passed

generate_adaptive_trace.py / run_competition_metrics.py --help
passed

Markdown相对链接：118 files，81 links，0 broken
git diff --check：passed
```

兼容性定点复核继续成功加载现有480请求v2 bundle（trace SHA
`47c3ccd6aa224e4d34ae76d7ddb9dc766e4a42a000d78acdec19888259645a7d`）及两份80请求v1
bundle；v3没有改写历史schema语义。

本地尝试用Qwen3-1.7B缓存只加载tokenizer物化4096-token v3时，发现`tokenizer.json`为Git LFS
指针并由`AutoTokenizer(local_files_only=True)`拒绝；没有生成或采信bundle。该模型不是云端
资格模型，后续必须使用云端实际Qwen3-4B snapshot。

## 提交与外部访问检查点

- 本地代码候选已提交为`15e6b3b`，提交前完整测试为740 passed，工作树随后只增加本节状态
  文档。
- `git push origin gzy`因当前GitLab口令不可用而失败；本地分支相对`origin/gzy`为ahead 1，
  没有声称已推送。
- `/tmp/proj21-git-askpass`、Git临时密码、云端SSH askpass/密码和控制socket均不存在；
  `ssh -o BatchMode=yes`访问云端被拒绝。因此没有启动Qwen3-4B物化、原生资格或策略校准。
- 恢复凭证后先推送并核对本地/远端SHA，再只在云端detached clean worktree运行；凭证不得
  写入本文件、shell history或仓库。

## 当前唯一任务

先完成本地全量/静态验证和独立审计，形成候选提交；然后在云端Qwen3-4B snapshot上重新物化
v3并复核tokenizer/LCP/lineage/arrival身份。策略校准前，仍须在同一最终候选上补
restart/corruption三运行、事件/索引/文件账本对账及受影响最小功能资格；资格未闭合则不启动
策略校准。

校准必须同时满足：

- 相同SAVER数据面、trace、资源、arrival、SLO和正确性；
- LRU无Ghost/在线更新；
- 两点均有真实物理外部恢复；
- 策略动作和物理淘汰/恢复可按请求与phase归属；
- 出现可解释的策略选择和物理结果差异。

若仍只有权重变化而无物理分叉，返回trace/策略设计，不增加seed、不启动正式矩阵。

## 后续顺序

1. 完成本地全量/静态验证、审计并冻结v3候选提交。
2. 云端Qwen3-4B物化v3，再补restart/corruption三运行、账本对账及最小原生资格。
3. 极少量online/LRU策略校准；无物理分叉就返回设计。
4. 通过后做顺序平衡、多seed、SLO边界正式pair。
5. 书面Go/No-Go通过后解冻四项指标、系统开销、容量和跨connector矩阵。

## 停止条件

- 请求身份、trace SHA、arrival、输出正确性或pair合同失败；
- 30秒stall复发、引用/预留未释放或资源无界；
- 两策略数据面或资源不一致；
- LRU出现学习事件；
- 没有物理恢复却被计为SAVER性能点；
- 没有可解释物理分叉。

本交接不包含凭证和大日志，也不是性能结论。
