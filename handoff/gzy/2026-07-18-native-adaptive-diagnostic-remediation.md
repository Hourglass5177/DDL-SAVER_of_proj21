# 原生 Linux 自适应诊断修复与定点记录（2026-07-18）

## 范围与提交

- 起点：`656c50e`（已先正常推送）。
- 本轮修复并已推送：`061d5da`、`17152fd`、`f9bc3b5`、`46f6d2e`（当前 `origin/gzy`）。
- 重点是 custom trace 回放、逐请求输出长度、策略事件归属和诊断门禁；没有改动 admission、tier、refcount、payload 或 SSD 事务语义。

## 修复决策

1. runner 从当前解释器同目录或 `vllm.entrypoints.cli.main` 解析 vLLM CLI，避免非交互 conda 环境中 `vllm` 不在 `PATH`。
2. custom dataset 显式传 `--custom-output-len -1`，保留 trace 每条 `output_tokens`，而不是被 vLLM 默认 256 覆盖。
3. 同步 `ReqContext` 路径的 policy decision/access/reuse/ghost/weight/fallback/backing/sticky 事件原样写入非空 `request_id`；异步 SSD、eviction 和无 owner 事件保持 aggregate-only。
4. 汇总器只在 trace marker 唯一且其后首段为合法索引时识别 vLLM 的 `cmpl-...` request-ID envelope；重复 marker 或越界索引保持 unassigned。混合 trace 的 SAVER 点要求至少一条已归属的策略**动作**事件，`recompute_profile_*` 单独不能满足门禁。

长期契约已更新到 `docs/policy-contract.md`。

## 验证

### 本地单测

- `python -m pytest tests/test_saver -q`：`366 passed in 10.75s`（`46f6d2e`）。
- 聚焦 policy/competition 测试：`80 passed in 5.04s`。
- `git diff --check`：通过。

这些仅证明局部行为和 runner/telemetry 契约，不证明真实恢复或性能。

### 原生 Linux

环境：原生 Linux，RTX 4090（24 GiB），Qwen3-4B 本地 snapshot，PyTorch 2.11.0+cu130，vLLM 0.23.0，`mlt-mode=auto`，`run` scoped SSD。为 vLLM custom dataset 安装了缺失的 `pandas`，未升级推理栈。

- 目标环境全量单测：`364 passed in 17.02s`（`f9bc3b5`）；随后 `46f6d2e` 的 competition 聚焦测试 `44 passed in 0.38s`。
- 2048 完整 SSD 功能资格（此前工件）：`tier_stress --require-offload-roundtrip` 的 `mlt off/auto/on` 均通过；存在 demote/promote、SSD 读写、external-hit 和正确性门禁。该资格工件不用于性能横比。
- 16 请求 mixed diagnostic，零 warmup，2048：
  `tmp/adaptive-mixed-diagnostic-16-2048-requestidfix-20260718-46f6d2e/`
  - SAVER trace/数组/正确性通过；进程树和 GPU 资源采样有效；策略动作归属 `1739`，aggregate-only `123`；CPU-tier 外部恢复 `80` tokens。
  - native 同样通过 trace/数组/正确性和资源归属。
- 同构 4096 定点：
  `tmp/adaptive-mixed-diagnostic-16-4096-20260718-46f6d2e/`
  - 两模式均为 16/16 完成、零逐请求错误、输入/输出数组零错位、配对 digest 零不一致、资源采样有效。
  - SAVER 策略动作归属 `3402`，aggregate-only `120`；CPU-tier 外部恢复 `368` tokens。
  - SAVER mean/p95 TTFT：309.9/332.5 ms；mean/p95 E2E：863.0/892.7 ms。native 为 287.6/299.5 ms 和 824.6/840.0 ms。

## 证据限制与结论

- 两个 online 点的 achieved/offered 均低于 0.9：2048 SAVER/native 为 0.8352/0.8840，4096 为 0.8490/0.8575。因此 `throughput_modes_valid=false`，它们不是正式 goodput 点，不能据此报告吞吐改善、相对比例或“不弱于基线”。
- mixed diagnostic 只含一个完整 prompt 配对；它验证 trace 绑定和正确性门禁，不替代多重复正式性能评估。
- 两个诊断点的 `promote_count=0`，实际复用 tier 是 CPU，不能称为三级性能。完整 SSD 往返仍以独立 2048 tier-stress 功能资格为准。
- SSD backing 效用在本窗口右删失；不能写作长期最终价值。

## 下一步

1. 先隔离 native 与 SAVER 同时低于 achieved/offered 门槛的到达计划/测量窗口语义，保留固定 trace 与门槛，不能靠降低门禁获得通过。
2. 只有获得零错误、资源/正确性/策略归属齐全且正式 goodput 通过的同配置点后，才做少量重复并讨论基线、LMCache 或性能结论。
3. 不跑完整矩阵、context sweep、压缩或策略消融；继续按错误修复优先级推进。
