# DDL-SAVER 当前状态

> 2026-08-08。本文只保存恢复当前工作所需的事实；历史过程查看 Git。

## 性能结论冻结

2026-08-08 workload/runner/metric 审计发现旧固定点由等长平坦 prefix、相邻重复、跨 phase
并发和错误复用分母主导。此前发布的 `tiered-second-touch-exchange.v1` 数字降级为诊断记录，
不能再支持多会话增长、有效上下文扩展、渐进适应或一般命中率结论。capacity boundary 与 reuse
rate 在新的单变量合同和原生 A/B 完成前均无正式结论资格；当前 chain 状态为 No-Go。

## 已完成且不重做

- CPU primary、SSD staging、完整块 promotion、GPU APC admission/victim hook、64 项 victim 窗口和
  selected→applied closure 均保留 vLLM allocator/refcount 所有权；SSD 整批发布、并发上限、CRC32
  和 promotion fail-open 未退化。
- 活跃策略只保留`lru`与`chain`。canonical suite 已恢复十个互补点及真实 parent/depends、phase
  barrier、token LCP、model route、单变量 capacity 和 tier geometry；非 tier 历史容量只作描述。
- 原生 runner 在启动前核对最大请求与 GPU block geometry；probe 前冻结 measured metrics，probe
  不污染吞吐、物理 prefix、fallback、tier store 或资源统计。
- 输出资格改为测量阶段显式 target 对比同 server salted GPU reference；物理来源只取 target 原请求，
  不再要求探针阶段重复 SSD 命中。
- vLLM 将 GPU`num_computed_tokens`传给 SAVER manager；promotion/direct-ready load 能把 GPU prefix
  base 合入绝对逻辑位置，scan 外 key 保持 batch-only。云端受影响测试在`9e5ece1`为71项、在
  `970509f`为57项通过。
- 旧 replay、退休策略、历史 trace 和旧性能数字不恢复、不重跑；历史过程只查 Git 与保留工件。

## 当前任务

当前 chain 原生 tier 正确性资格为 No-Go。停止性能实验和模型重跑；下一任务只能修复已定位的
direct-ready scan 时序，并调查同一 prompt 在 external recovery 与 GPU reference 间的首 token 差异。

## 下一步

1. direct CPU-ready 命中会在本 schedule 的`on_schedule_end`前进入`prepare_load`；应直接从仍活跃的
   scan 读取已冻结 base 和 key map，不能等待 schedule-end 才发布位置。只补该时序聚焦测试。
2. 保持 b09 为 tier 输出 target：它在最近两次原生 run 均实际包含 SSD；每次仍必须由 measured
   completion 重新证明来源。不得退回不稳定的 b06 或动态挑选通过项。
3. external target 与串行 GPU reference 的首 token 分别为`1`和`3`。先在相同调度边界比较输出或
   logits，区分低精度 batch-shape 分歧与 KV payload 错误；严格输出门禁暂不放宽。
4. 上述两项修复需新的书面 Go 后才运行一次 tier 正确性点；通过前不运行 LRU/chain A/B、容量、
   rate、seed、heldout、goodput 或有效上下文搜索。

## 停止条件

- 最新 authority：`/root/autodl-tmp/d1d80bb-qualification/native-tier-chain-970509f/result.json`，
  commit`970509f`、dirty=false、Qwen3-4B、3 RPS、GPU/CPU/SSD=160/192/224、48/48请求成功。
- tier qualification有效：45次CPU store、57次SSD store、476个CPU→SSD重叠key-block；b09 measured
  source为`cpu_primary + ssd_promotion`。
- 16个external completion中12个已有完整绝对位置（9 direct、3 promotion），4个即时CPU-ready请求
  仍为`prepare_key_order/load_batch_only`，因此物理prefix保持N/A而不是推测数值。
- b09 target和GPU reference的prompt/output token数相同、reference cached=1584，但文本首token为
  `1`对`3`，输出资格失败。吞吐和goodput数字因此无性能结论资格。
- 本轮已达到同失败路径的复跑上限；三个可再生528,495,744-byte SSD slab及临时vLLM wheel/source
  已清理，原始events、requests、result和server log保留，云端验证worktree clean。

## 必须保留的正确性边界

- vLLM 拥有 allocator、ref count、free queue 和物理槽；SAVER 只选动作。
- SSD 正命中要求完整 payload、exact key/group/length 和 CRC32 通过后一次提交 CPU。
- store 整批成功后才发布；活跃读取槽不可复用；I/O jobs 与 bytes 有硬上限。
- A/B 使用同一模型、trace、arrival、geometry、资源和 GPU blocks；结果记录 commit/dirty、环境、
  完整 argv 与工件路径。
- phase 是执行 barrier；下一 phase 的任何请求不得早于上一 phase 全部完成。
- reuse 分母只使用 tokenizer 验证的完整 block LCP；缺少 cached detail 或 external telemetry 时 N/A。
- tier workload 的 nominal GPU/CPU/SSD 区间只用于设计校验；正式资格还必须同时观测到完成的 SSD
  store，以及 recall 请求对应的 `ssd_promotion`，否则结果标记为 tier pressure 不合格。
