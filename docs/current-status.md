# DDL-SAVER 当前状态

> 2026-08-09。本文只保存恢复当前工作所需的事实；历史过程查看 Git。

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
- 输出资格使用稳定suffix的测量阶段target，对比同server、同cached boundary的GPU reference；物理
  来源只取target原请求，tier只要求任一external，SSD压力由独立tier qualification证明。
- vLLM 将 GPU`num_computed_tokens`传给 SAVER manager；promotion/direct-ready load 能把 GPU prefix
  base 合入绝对逻辑位置，scan 外 key 保持 batch-only。云端受影响测试在`9e5ece1`为71项、在
  `970509f`为57项通过。
- 旧 replay、退休策略、历史 trace 和旧性能数字不恢复、不重跑；历史过程只查 Git 与保留工件。

## 当前任务

本轮tier固定点修复与Fast A/B已完成；chain在物理prefix与吞吐guardrail均败于LRU，停止该方向。

## 本轮书面 Go

- 用户已于2026-08-09授权本轮修复、模型复跑和性能比较。
- 正确性固定点保持 Qwen3-4B、`tier-growing-recall`、48请求、3 RPS、GPU/CPU/SSD=160/192/224、
  `max_model_len=2048`与chain；先要求请求、输出、物理prefix和tier qualification全部有效。
- 正确性通过后只补一次同commit、trace、arrival、模型和geometry的LRU baseline；chain正确性run直接
  作为Fast candidate，不重复运行。
- Fast主指标为物理连续prefix tokens严格高于LRU；guardrail为request goodput和total-token
  throughput均不低于LRU，失败请求为0，输出与物理来源有效。
- 任一正确性条件失败立即停止；Fast无收益或guardrail回退时不扫rate、capacity、seed或阈值。
- Candidate重复、heldout、goodput边界、容量和有效上下文搜索仍需另行书面Go。

## 下一步

1. direct CPU-ready 时序已改为由`prepare_load`直接消费 active scan 的冻结 base 与 key map；云端
   manager生命周期聚焦3项、同边界probe聚焦8项通过，48e1d4f原生run的物理prefix已恢复有效。
2. 旧b09尾部使Qwen首token候选精确同分、margin=0，纯GPU同boundary也会在`1`/`3`间翻转；这已证明
   是benchmark误判而非数据损坏。output probe target的最后suffix改为重复单token稳定锚点。
3. 保持b09为固定output target；LRU从CPU恢复，chain从CPU+SSD恢复，均为完整external load且输出
   正确。不得动态挑选通过项，也不得把具体CPU/SSD来源写成跨策略共同门禁。
4. 稳定锚点在纯GPU 1,344/1,472-token boundary均逐字生成32个` A`，全序列最小top1-top2 margin
   分别为6.25/6.125；018b2a6 chain原生正确性已通过，LRU/chain均为48/48成功且物理/tier有效。
5. output target要求任一完整external恢复；具体CPU或SSD来源由策略决定，SSD promotion另由tier
   qualification证明。018b2a6 LRU的b09为CPU，chain为CPU+SSD，两者输出均与GPU reference一致。

## 停止条件

- 最新authority：`/root/autodl-tmp/d1d80bb-qualification/fast-comparison-b52d4eb.json`；LRU与chain
  原始run分别在`native-tier-lru-018b2a6`和`native-tier-chain-018b2a6`，commit`018b2a6`、dirty=false、
  Qwen3-4B、3 RPS、GPU/CPU/SSD=160/192/224、均48/48成功。两者run contract相等。
- 新manifest的trace与两次run所用trace逐字节相同；在`b52d4eb`的`any_external`合同下离线重算，
  LRU与chain output qualification均有效，physical和tier qualification也均有效。
- chain观测45次CPU store、58次SSD store、478个CPU→SSD重叠key-block；LRU分别为48/75/488。
  chain b09的0..41 blocks为GPU-local、42..83为完整external，连续命中1,344 tokens。
- GPU reset保留external connector后的singleton b09命中1,472 tokens，输出仍为`1a355...`；纯GPU
  1,344/1,472-token reference也能生成同一文本。旧prompt首token多个候选logprob完全相等，差异来自
  退化输出负载而非CPU/SSD payload。
- Fast结果：LRU为37,744/40,912 tokens（92.2566%），chain为36,688（89.6754%），chain减少
  1,056 tokens、回退2.5812 pp；gpu-fit持平，cpu-spill/ssd-spill/recall分别少512/272/272 tokens。
- chain request goodput为2.9425 RPS，低于LRU 2.9821；total-token throughput为3154.38 tok/s，低于
  LRU 3196.85。chain TTFT P95为163.82 ms，LRU为95.62 ms，Fast判定No-Go。
- 聚焦测试为canonical/metrics/runner 52项与vLLM manager/metrics 20项通过；云端worktree clean。
- 不重复LRU、不扫描rate/capacity/seed/阈值、不为该结果写chain v2微补丁。下一轮若另获Go，先分析
  keep/demote/drop跨层动作与I/O写放大，不继续给当前survival打补丁。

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
