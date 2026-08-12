# DDL-SAVER 当前状态（2026-08-13）

## 已完成且不重做

当前冻结候选为：

`last-copy deterministic placement -> per-tier Regret2 residual learning`

- last-copy 与 source-slot 先处理确定性的三级所有权和迁移事务。
- Regret2 在 GPU、CPU、SSD 分别让 LRU 与 reuse-prefix 两个专家竞争，只选择释放单位相同、完整且
  可立即终结的计划；实际应用后等待 request clean finish 提交反馈，abort 丢弃。
- `lru` 是公平基线，`chain` 是冻结的历史学习对照。二者保持 vLLM 原生 GPU LRU。
- `regret2` 仅在单 KV-group 模式注册有界 GPU APC hook；hybrid 模型保持原生路径。
- active-KV 是独立数据面能力；FP8 是固定表示。两者的收益均不得计入 Regret2 策略增量。

旧 GPU soft-retention、observation-only chain、局部 rank、second-touch、direct SSD→GPU、各类
active-KV 常驻/协同变体及失败的 placement 公式已经退役。原因和精确过程由 Git 保存，不重做旧矩阵，
不靠追加 seed、rate、阈值或同一动作空间内的微调复活。

## 冻结证据

正式固定点为 Qwen3-4B、FP8/Triton、3 RPS、32 output tokens、16-token block、GPU/CPU/SSD=
`160/192/224` blocks。`regret2-long-480` 含 64 个会话、10 个连续 48 请求窗口；前 2 个 warmup，
后 8 个评分，累计完整逻辑工作集为 `768/832/1088/1344/1344 blocks`。

| run | 评分窗口 continuous physical | 全 trace continuous physical | request throughput | mean/P95 TTFT |
|---|---:|---:|---:|---:|
| LRU | `40,960/89,088` | `44,032/95,232` | `2.997461 req/s` | `53.010/102.615 ms` |
| frozen chain | `36,864/89,088` | `39,936/95,232` | `3.000501 req/s` | `40.295/55.346 ms` |
| regret2 | `48,896/89,088` | `52,064/95,232` | `2.998284 req/s` | `58.564/101.962 ms` |
| regret2 repeat | `48,864/89,088` | `52,032/95,232` | `2.998776 req/s` | `56.826/97.263 ms` |

- repeat 相对 LRU 为 `+7,904 tokens / +19.296%`，相对 frozen chain 为
  `+12,000 tokens / +32.552%`；全 trace 相对 LRU 为 `+18.169%`。
- repeat 吞吐为 LRU 的 `100.044%`，mean/P95 TTFT 为 `107.198%/94.784%`，通过
  `95%/110%/120%` guardrail。
- 四个 run 均 `480/480` 成功，physical 与 tier 资格有效。chain 与两次 Regret2 的动态
  `any_external` 探针证明真实 CPU/SSD 完整 load 的 192-token 边界与同服务 GPU reference 一致。
- 首轮 Regret2 有 563 次专家分歧选择并全部应用；GPU/CPU 都实际选择过两种专家，反馈均来自 clean finish。
- 最终 Release 为 `277 passed`，compileall 与 `git diff --check` 通过。

原始工件保留在云端 `/root/autodl-tmp/regret2-formal-20260812` 的 `bundle/`、`runs/` 和 `release/`；
它们未镜像到本 checkout。每个可交接 run 目录包含 `result.json`、`requests.jsonl`、`events/`、
`server.log` 和必要的输出探针。

## 其他已闭合能力

- last-copy pairwise 192 点把全 trace 连续物理 prefix 从 `16,896` 提高到 `24,576`（`+45.45%`）；
  这是确定性放置收益，不是在线学习收益。
- service-qualified working-set lower bound 为 `>=378/132=2.863636x`；C576 的
  `>=4.363636x` 未通过绝对 goodput，不得写成服务能力。
- active-KV 在固定 footprint 下把完整 parent-chain 请求从 159 页扩到 287 页，得到
  `>=1.805031x` lower bound；GPU oracle 的额外资源不计入候选，也不与策略收益相乘。
- 旧 chain 六场景矩阵已有五个正确性合格点正收益或非退化；突发多租户点因输出 oracle 失败为 N/A。

命中率只用物理 token counter；TTFT/E2E 是服务延迟，不冒充 KV 访问延迟。多模型、多硬件、统一官方
benchmark 与任意最大上下文尚无证据。

## 当前唯一任务、下一步与停止条件

feedback-v2 的反馈正确性和原生非退化资格已经闭合，不再重跑旧消融。当前唯一任务切换为
**expected-recovery-cost 第三专家 shadow 评估**：先证明它相对 LRU/reuse-prefix 具有动作独立性和更低的
归一化反馈损失，再决定是否进入在线选择；shadow 不改变现有两专家动作和原生数据面。

- 固定点：现有 `regret2-long-480`，Qwen3-4B、FP8/Triton、3 RPS、32 output tokens、16-token block、
  GPU/CPU/SSD=`160/192/224` blocks；前 2 个窗口 warmup，后 8 个窗口评分。
- 两专家 feedback-v2 新 baseline：评分/full continuous physical `48,672/51,744`，GPU-local/external
  来源 `224/48,448`；公平冻结 LRU 评分为 `40,960`。后续第三专家在线增量只与该修复后 baseline 比较。
- 已完成离线语义资格：两个开发 trace 的 cost attribution coverage 为 `99.774%/100%`，censor rate
  `0.226%/0%`；v2/v1 评分 physical 均持平。它证明反馈基础可信，不是性能 No-Go。
- feedback-v2 的首次原生实现虽保持 scored physical `48,672`，但 mean/P95 TTFT 为
  `63.53/107.32 ms`，因此当时不能视为合格。request×tier 聚合修复将反馈更新从每 content event
  收敛为每 clean request、每 tier 一次，并保留事务、反事实成本与 abort rearm，mean TTFT 恢复到
  `61.24 ms`，但仍未通过冻结 LRU guardrail。
- 根因消融确认最初的 `legacy_v1` shadow 并未复现冻结 v1：它把 selection loss 按 content event
  衰减，冻结 v1 则按每个 clean request、每 tier 聚合并衰减一次。修复 request-grain 与 clean-order
  后，`legacy_only` 原生 scored physical 为 `48,848`，相对冻结 v1 仅 `-16 tokens`；mean/P95 TTFT
  为 `61.97/101.16 ms`，较错误消融的 `64.83/109.43 ms` 明显恢复，但 mean 仍未通过 LRU guardrail。
- 修复消融与冻结 v1 的 CPU/SSD 恢复为 `27,264/24,288` 对 `28,704/22,912 tokens`，仍有约
  `1,376 tokens` 下沉到 SSD；GPU 专家选择为 LRU/reuse-prefix `170/234`，冻结 v1 为 `77/371`。
  因此剩余根因优先定位事务 candidate 生命周期和 supersession 语义，不再把 v2 成本计时视为唯一热路径根因。
- 独立 exact-v1 ledger 进一步闭合了该偏差：只在消融模式复现 v1 的 clean 后发布、多 candidate ref、
  无 same-tier supersession 与 request/tier 更新时钟。原生 scored/full physical 恢复为
  `48,864/52,032`，GPU 选择 `77/371`、CPU 选择 `18/89`，均与冻结 v1 完全一致；CPU/SSD 来源仅差
  `32 tokens`，goodput 为 `2.99840 req/s`。mean/P95 TTFT 仍为 `61.28/100.08 ms`，相对冻结 v1
  `+7.84%/+2.89%`。该消融当时已排除策略动作和层级位置；后续 diagnostic-only 计时进一步把剩余延迟
  定位为 resident-index 的重复破坏式遍历，并已由下述等价快路修复。
- 原生非退化门槛保持：代表性输出正确且真实完成 CPU/SSD load；评分 continuous physical
  `>=48,376`；请求/Token 吞吐均 `>=95%` LRU；mean/P95 TTFT 分别 `<=110%/120%` 冻结 LRU。
- expected-recovery-cost shadow 必须在两个开发 trace
  上具备足够分歧与覆盖且归一化损失比最佳现有单专家低 `>=5%`，才进入在线固定点。在线增量还需
  相对修复后的两专家 feedback-v2 `>=3%` 且 `>=1,024 tokens`，否则删除在线路径。
- 最终候选才逐步运行四个独立 480 请求长场景；至少 3/4 相对各自 LRU 同时提升 `>=5%` 且
  `>=1,024 tokens`，第四个不低于 `-1%`，并继续满足吞吐与 TTFT guardrail。主固定点只重复一次，
  两次候选结果差异 `<=1%` 且均达标。若中途已经不可能满足 3/4，立即停止剩余矩阵。

实现结果：

- feedback-v2 已将 exact applied action 立即登记为 provisional ledger；action/feedback request 分别执行
  clean/abort，feedback abort 会 rearm；同请求动作不自反馈；chosen、counterfactual 和 overlap 分别按
  事实或动作时 fallback 成本归因；空请求不衰减，缺失/失配显式 censor。
- source cost 使用 complete access 路径的 CPU transfer、SSD worker EWMA 与 recompute EWMA，并按
  recompute cost 归一化；逻辑重计算世代跨三级迁移保持不变，不依赖物理 block ID。
- 按 request×tier 聚合反馈后，原生 scored/full physical 为 `48,672/51,744`，相对冻结 v1 仅
  `-0.393%/-0.554%`；来源固定为 GPU-local/external `224/48,448`，后续热路径优化未改变任何动作或来源。
- diagnostic-only 分段计时定位到真实根因：CPU resident-index 规划被调用 `5,998` 次，累计
  `39.25 s`，但只有 `74` 次进入专家选择。旧 `plan()` 通过破坏/恢复可变堆读取候选，并且 LRU 已失败时
  仍完整扫描 value 堆。非破坏式 heap frontier 保持 pop 顺序、heap、positions、版本和策略时钟不变；
  LRU impossible fast-fail 再跳过不可能改变结论的第二次扫描。
- 最终原生 fixed point 为 `480/480` 成功，输出与 tier 资格有效；scored/full physical
  `48,672/51,744`，吞吐/goodput `2.99877 req/s`，mean/P95 TTFT `55.33/95.80 ms`，mean/P95 E2E
  `341.15/385.59 ms`。相对冻结 LRU，physical `+18.83%`、吞吐 `100.04%`、mean/P95 TTFT
  `104.37%/93.35%`，全部通过门槛；相对修复前 v2，mean/P95 TTFT 改善 `9.66%/3.74%`。
- 单 KV-group GPU selector 快路经动作等价验证后原生无可信收益，已撤回；此前跳过二次 observe 和批量
  resident touch 均改变策略时钟并显著恶化，保持撤回，不再复活。
- 唯一一次根因修复后，同一离线 `2x2` 复跑中：`regret2-long-480` v2/v1 评分 physical 为
  `64,832/64,832`，`regret2-scan-drift-480` 为 `50,560/50,560`，两者增量均为 `0% < 3%`。
  long 的 coverage/censor 为 `99.774%/0.226%`，scan-drift 为 `100%/0%`；capacity censor 均为 0，
  epoch mismatch 从 `1,436/87` 降至 `19/0`。反馈质量门槛通过；命中率持平符合漏洞修复预期。
- 三个新 480 请求长场景及活跃语义测试已经保留，供未来新的结构性策略使用；它们不构成本轮
  performance qualification。

下一步实现 expected-recovery-cost 第三专家 shadow，复用现有 action-time fallback source/cost 与在线复用
信号，不改变当前两专家选择。先做两个开发 trace 的离线 shadow；达到 `>=5%` 反馈优势才进入原生在线候选。
四场景在线矩阵、heldout、容量搜索、800 请求扩展、额外 seed/rate、`M_working-set` 与 goodput 边界
仍不运行。冻结 v1 与修复后 v2 的正式性能证据继续有效。
