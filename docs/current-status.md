# DDL-SAVER 当前状态（2026-08-17）

本页只保存当前可恢复状态；历史过程由 Git 保存。

## 已完成且不重做

- 8 个业务场景、2 个退化护栏和独立 active-KV 赛道已经进入统一 workload/trace 生成与原生 runner。
- 正式策略收敛为 `LRU + reuse_prefix` 双专家 Regret2；第三专家已放弃，不进入正式 arm 或矩阵。
- 双专家反馈已改为连续物理前缀目标，并保持 tier-local paired advantage、last-copy 放置和三级迁移。
- growth prime、外部恢复归因、首次 prefill/抢占恢复区分、权威 lookup position、事件排空和资源采样
  已闭合。本轮策略、runner 与测量合同批量修复后的全仓复跑为 `832 passed`。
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

上一轮 400-request 固定验证只作为失败诊断，不作为性能结论：Shared-prefix 的 Regret2 连续物理命中
相对同轮 LRU 为 `-2.2017pp`，Multi-turn RAG 为 `-6.0876pp`。两场景均表现为保留更多 GPU-local
散片，却丢失更多跨层连续可恢复前缀；Multi-turn 的恢复进一步下沉到 SSD。

三条独立静态审计确认了共同根因，并已一次性批量修复：

- 正式反馈目标是连续物理前缀，但正式 arm 曾关闭 prefix closure；reuse-prefix 实际按独立内容热度
  选 victim，可能淘汰前驱并留下不可用后缀。现在 GPU、CPU、SSD 均从完整合法候选集合生成 closure 计划；
- CPU/SSD 原 online 路径只在已经截断到 required units 的集合上重排，无法替换 victim；现在直接从完整
  resident snapshot 选取，同时保持完整 group、backing、copied/unique 配额和 last-copy 规则；
- paired advantage 曾只在合法双 owner 更新时衰减，旧阶段优势可跨窗口滞留；现在按实际 clean feedback
  的 tier 老化，action supersession 按实际应用顺序归属；
- feedback 的可复用前缀曾由历史访问次数推导；现在只使用初始 GPU prefix 和已完成的 CPU/SSD/GPU
  物理恢复位置；
- output probe 曾按每臂运行结果动态替换 target 和边界。现在 manifest 固定 target 与完整 block boundary，
  Shared-prefix 为 93 blocks，Multi-turn 为 72 blocks；每臂都执行固定边界 external isolation 和独立 GPU
  reference；
- 跨臂只比较公共执行合同，不再要求两个不同缓存轨迹的全部生成文本逐字相同。每臂输出正确性只与自己的
  同边界 GPU-resident reference 比较；headline throughput 与命中率、外部延迟统一使用 scored window。

本机完整回归为 `832 passed`，compileall 与 `git diff --check` 通过。当前唯一任务是提交、同步两台
5090D，然后并行执行一次 Shared-prefix 与 Multi-turn 的固定双臂验证；验证前不再改策略或参数。

## 下一步

1. 同轮重跑 Multi-turn 与 Shared 两臂，验证三级 prefix closure 是否消除连续物理命中退化，并验证
   固定 72/93-block external isolation、同边界 GPU reference 和事件排空。
2. 若仍退化，冻结实验并依据同轮 closure plan、tier source 和 paired advantage 事件做一次静态根因审计，
   不做权重或阈值参数扫描。
3. 若双专家闭合，选择一个实际发生较多抢占的场景，对比 `regret2_two` 与
   `regret2_preemption`；无明确收益即保留原 `sql` 抢占策略。
4. 策略候选冻结后再执行 8+2 正式大规模矩阵，并按场景分别报告五项指标，不跨场景平均。

## 停止条件

- 输出、真实 GPU load、事件排空或同边界公平性失败：立即停止性能解读。
- 候选连续物理复用显著退化：先修双专家目标或实现，不用 TTFT/吞吐掩盖有效上下文损失。
- 抢占候选不能改善抢断次数或主要指标：停止该方向，不增加参数矩阵。
