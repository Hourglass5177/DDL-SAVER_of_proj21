# DDL-SAVER 当前状态（2026-08-12）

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

当前没有获批的性能冲刺。仓库文档与分支收敛完成后保持冻结；heldout、容量搜索、800 请求扩展、
`M_working-set`、goodput 边界和新矩阵都必须获得新的书面 Go 才能运行。若未来启动冲刺，只选择一个
瓶颈、一个主指标、一个固定点、一个 baseline 和一个 guardrail；无预设最小收益立即停止。
