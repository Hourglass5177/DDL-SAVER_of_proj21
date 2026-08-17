# DDL-SAVER 当前状态（2026-08-17）

本页只保存当前可恢复状态；历史过程由 Git 保存。

## 已完成且不重做

- 8 个业务场景、2 个退化护栏和独立 active-KV 赛道已经进入统一 workload/trace 生成与原生 runner。
- 正式策略收敛为 `LRU + reuse_prefix` 双专家 Regret2；第三专家已放弃，不进入正式 arm 或矩阵。
- 双专家反馈已改为连续物理前缀目标，并保持 tier-local paired advantage、last-copy 放置和三级迁移。
- growth prime、外部恢复归因、首次 prefill/抢占恢复区分、权威 lookup position、事件排空和资源采样
  已闭合。最近一次相关全仓复跑为 `682 passed`；本轮抢占适配聚焦回归为 `129 passed`。
- 候选 trace 规模 `400` 只用于策略筛选；正式报告仍要求每场景至少 `800` 请求和完整容量轴。
- 队友抢占工作已适配当前架构：真实 scheduler hook、请求级 victim-set 规划、active-KV 单请求 streaming，
  以及优先选择拥有更多连续 CPU-ready KV 前缀的抢占候选。
- 正式矩阵只包含 `lru`、`regret2_two`。`regret2_preemption` 是单变量候选，不会自动进入正式矩阵。

## 5090D 环境结论

- 两台云机均为 RTX 5090D 32GB、90GB 可用内存、250GB 数据盘，模型和仓库已迁移。
- PyTorch 使用 CUDA 13.0，FlashInfer 为 0.6.12；系统默认 `nvcc` 是 CUDA 12.8，但 conda 环境已包含
  CUDA 13.2 compiler。
- FlashInfer 0.6.12 在 SM120 上要求实际选择的 compiler 至少为 CUDA 12.9。默认 CUDA 12.8 会让目标
  架构集合为空，随后产生误导性的 `sm75` 报错。
- 原生运行必须把 `CUDA_HOME` 和 `PATH` 指向 conda 内 CUDA 13.2。该配置已经验证 FlashInfer 识别
  `120f`、vLLM 使用 FlashAttention 2、HTTP health 成功且真实推理请求返回成功。
- `VLLM_USE_FLASHINFER_SAMPLER=0` 只关闭 sampler，不能替代正确选择 CUDA 13.2 compiler。

## 当前唯一任务

Multi-turn RAG 的 400-request 两臂已经在 CUDA 13.2 环境合格完成。Regret2 相对 LRU 的共同窗口
连续物理命中为 `-1.3454pp`，吞吐为 `-0.0011%`，mean TTFT 为 `-0.421%`，外部 KV 平均访问延迟
为 `+24.648%`。w04 的 reuse 全接管带来 `+4.544pp`，但热点切换后的 w05 仍保持 84.3% reuse，
命中转为 `-8.161pp`。

根因是 `continuous_prefix_v1` 曾把 smooth WRR 改成正优势触发的确定性接管。当前工作树已恢复持久
current 的 smooth WRR，权重只由连续前缀 paired advantage 产生；旧 score 不能覆盖该目标，LRU 始终
保留曝光。

Shared-prefix 的 LRU 完成 400/400，但 output isolation 只恢复 93-block growth target 的前 64 blocks。
静态根因是新增 29-block suffix 只有一次 owner，未进入 deferred SSD backing，随后被 filler 压力丢失。
首版把所有 growth suffix 直接加入 urgent backing，污染了正式数据面并造成数万次重复 SSD 提交；该方向
已撤回，相关失败结果不用于性能判断。

完整静态审计后已经批量闭合：

- output isolation 在 GPU-only reset 后精确重放 93-block boundary，通过既有
  `touch → upgrade_backing_for_reuse` 自然获得 SSD backing，不修改正式 growth 放置；
- urgent backing 保留到成功或重试耗尽，inflight 防止重复提交；可行动 backing 进入 quiescence work state，
  terminal 不再提前 quiet；
- output comparison 接受 driver 传入的 `result.json`，使用不含 arm/代码身份的公共执行合同，并进入运行成功判定；
- 结果环境直接记录 `CUDA_HOME`、PATH 首项、实际 nvcc 和 FlashInfer sampler 开关。

runner/measurement 与 backing/quiescence 的合并聚焦回归为 `405 passed`。当前唯一任务是提交、同步两台
5090D，然后只做一次固定验证：Shared 两臂同时验证 93-block probe 与排空；Multi-turn 冻结合格 LRU，
只运行 smooth WRR Regret2。

## 下一步

1. 重跑 Multi-turn Regret2，验证 smooth WRR 是否消除 w05 的陈旧全接管与总体命中退化。
2. 重跑 Shared 两臂，验证 93-block growth target 的 external output qualification 和策略收益。
3. 若双专家闭合，选择一个实际发生较多抢占的场景，对比 `regret2_two` 与
   `regret2_preemption`；无明确收益即保留原 `sql` 抢占策略。
4. 策略候选冻结后再执行 8+2 正式大规模矩阵，并按场景分别报告五项指标，不跨场景平均。

## 停止条件

- 输出、真实 GPU load、事件排空或同边界公平性失败：立即停止性能解读。
- 候选连续物理复用显著退化：先修双专家目标或实现，不用 TTFT/吞吐掩盖有效上下文损失。
- 抢占候选不能改善抢断次数或主要指标：停止该方向，不增加参数矩阵。
