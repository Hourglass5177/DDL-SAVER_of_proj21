# ljx 离线 replacement adapter 实施记录

日期：2026-07-30
开发基线：`origin/gzy@9ecc76a`
工作分支：`ljx/policy-replay-adapters`

## 本轮交付

本轮在 Stage 0 冻结合同范围内完成三种纯离线 replacement adapter：

- `sieve-exact.v1`
  - FIFO 队列、hand 和 visited bit；
  - 命中只设置 visited，不移动对象；
  - eviction scan 清除已访问标记并继续扫描；
  - 只从 `EvictionContext.candidates` 中选择 victim。
- `arc-byte-aware.v1`
  - 维护 T1/T2/B1/B2 和按字节计量的自适应目标 `p`；
  - ghost list 只保留元数据；
  - ARC 理想 victim 不在 bounded candidate window 时，使用候选窗口内的确定性排序。
- `lhd-inspired-value-density.v2`
  - 只使用截至当前 decision 的频次、recency、logical bytes 和已验证成本样本；
  - 使用历史频次的逆立方事件年龄衰减，避免旧 phase 热点长期压制新工作集；
  - 成本 profile 必须通过合同校验且 model 身份匹配；
  - 缺失成本保持 `None`，进入保守的频次/新近度排序，不伪造为 0。

三种策略均通过 `EvictionPolicy` 的 `on_access()`、`select_victims()` 和
`on_feedback()` 接口运行。状态提交以 replay feedback 为准，不直接拥有或修改 resident
集合。异常、重复、越界或释放不足的选择继续由 Stage 0 replay 框架稳定回退 LRU。

## CLI 与输出

`python -m experiments.policy_replay replay` 新增：

- `--policy sieve`
- `--policy arc`
- `--policy value-density`
- `--cost-profile`，仅允许 value-density 使用

逐 decision 输出继续使用 Stage 0 decision trace 合同，包含 victim、候选 score/rank、
稳定 reason、policy state digest，并生成不含运行时计时字段的 semantic SHA。

## 验证结果

在独立云端 worktree `/root/proj21-ljx-adapters-9ecc76a`、基线 `9ecc76a` 上验证：

- adapter 定向测试：`10 passed`
- `tests/test_saver` 全集：`210 passed`
- module boundaries：passed
- repository hygiene：passed
- Python compileall：passed
- `git diff --check`：passed

定向测试覆盖三种策略的确定性、SIEVE visited/scan 语义、byte-aware ARC ghost 与反馈状态、
value-density 成本身份和缺样本行为，以及三种策略从 CLI 到 summary、decision trace 和
semantic SHA 的端到端输出。

value-density v2使用增量历史指纹生成确定性state摘要，避免每次decision重新序列化完整
历史；摘要包含历史规模、端点、指纹、配置和selected。候选衰减频次由context与history
确定，不再重复写入policy-owned state digest。

## 边界与后续门禁

本轮没有修改生产默认策略、SSD admission/load/prefetch、payload、allocator、ref count、
异步任务、manager 或数据面，也没有把 oracle 字段暴露给普通策略。

真实 Qwen3-4B 物化工件和完整 current-SAVER reference snapshot 尚未交付。因此当前结果只
证明 adapter 满足离线逻辑回放合同，不能据此声称超过 LRU，也不能形成物理命中、TTFT、
吞吐、GPU 恢复或其他原生性能结论。

正式工件到位后，下一步依次执行工件身份与 SHA 校验、LRU 逐 decision 重现、
current-SAVER snapshot 重现和 physical source reconciliation；全部门禁通过后，才进入
同输入离线策略比较。
