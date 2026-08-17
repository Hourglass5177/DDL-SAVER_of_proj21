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

两台 5090D 正在并行运行 400-request 候选点：

- Shared-prefix Fan-out：LRU 对双专家 Regret2；
- Multi-turn RAG：LRU 对双专家 Regret2。

两点都使用同一模型、arrival、tier geometry、workload 参数与 CUDA 13.2 环境。它们只验证增长链、
学习趋势和候选收益，不作为正式五指标报告。

## 下一步

1. 两个候选点合格后，比较连续物理复用、吞吐、外部 KV 平均访问延迟、mean TTFT 和资源占用。
2. 若双专家在增长阶段仍明显低于 LRU，沿动作/反馈和连续前缀归因做一次结构性修复，不扩矩阵。
3. 若双专家闭合，选择一个实际发生较多抢占的场景，对比 `regret2_two` 与
   `regret2_preemption`；无明确收益即保留原 `sql` 抢占策略。
4. 策略候选冻结后再执行 8+2 正式大规模矩阵，并按场景分别报告五项指标，不跨场景平均。

## 停止条件

- 输出、真实 GPU load、事件排空或同边界公平性失败：立即停止性能解读。
- 候选连续物理复用显著退化：先修双专家目标或实现，不用 TTFT/吞吐掩盖有效上下文损失。
- 抢占候选不能改善抢断次数或主要指标：停止该方向，不增加参数矩阵。
