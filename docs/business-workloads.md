# 业务 workload v3 与 business matrix

正式套件是 8 个业务场景 + 2 个退化护栏。active-KV 是独立的 **+1 赛道**，不计入
8+2 scorecard，也不与跨请求容量或策略收益相乘。

## 场景注册

| 类别 | 注册 ID | 语义重点 |
|---|---|---|
| 业务 | `longdoc` | 长文档审阅、扫描与稳定回访 |
| 业务 | `multi-doc-rag` | 有序多文档检索与重排 |
| 业务 | `multi-turn-rag` | 会话历史增长、检索替换与暂停返回 |
| 业务 | `long-chat` | 多租户长对话、休眠与唤醒 |
| 业务 | `tool-agent` | 工具等待、失败、重试与回滚分支 |
| 业务 | `coding-repository-agent` | 仓库读取、编辑、编译失败与复测 |
| 业务 | `shared-prefix-fanout` | system/schema/few-shot 共享前缀迁移 |
| 业务 | `mixed-production` | RAG、Agent、Coding 的混合生产流量 |
| 护栏 | `guardrail-symmetric` | 对称拓扑与对 LRU 友好的复用 |
| 护栏 | `guardrail-seeded-no-reuse` | 无跨请求复用时的管理开销 |

场景、拓扑、压力注入、窗口、租户身份和 token 物化均来自
`experiments/workload_generation/business_*.py` 的注册表。旧机制压力只作为注册场景的注入维度，
不单独形成 headline 场景。

## 正式矩阵

每个场景在同一组固定轴上运行四个系统：

| arm ID | 注册合同 |
|---|---|
| `saver` | 三级 last-copy + `lru/reuse_prefix` 双专家 Regret2 |
| `lmcache` | LMCache CPU + local-disk offload |
| `native` | 关闭 prefix caching 的纯 vLLM |
| `vllm_apc` | GPU-only vLLM APC；跨请求容量分母 |

每个场景都记录同一组五个 headline 指标，不跨场景平均：

1. `cross_request_effective_context`：对每个 progressive scored window 计算“tokenizer 实测可复用完整
   prefix blocks × 连续物理前缀复用率”，取最大等效可复用工作集，并除以同场景 GPU-only vLLM APC
   的最大等效值。该主指标不混入吞吐或 TTFT 门槛。
2. `cache_hit_rate`：score windows 内 560 个请求的连续物理 prefix reuse fraction；首个物理缺口即停止。
3. `total_token_throughput`：560 个 score requests 中成功请求的 input+output token / 计分窗口实测时长。
4. `external_kv_access_latency`：外部 retrieval 的平均访问延迟；没有外部物理负载时为合法 N/A。
5. `resource_usage`：CPU cores、RSS、进程读写字节、GPU memory 和 SSD footprint。

800 请求的 mean TTFT 单独报告，覆盖全部 formal requests；其计时不包含 dispatch lag。比较吞吐时
同时查看最大 dispatch lag，防止客户端排队制造虚假服务收益。`runtime_qualification`（请求成功、
输出资格、tier 资格、event barrier、runtime identity 等）是准入门槛，
不是可以替代上述五指标的平均分。比较只允许在同一
`scenario × tier_profile × context_limit × trace_request_count × pressure_intensity` 组内进行；
不同场景、不同 tier 或不同轴组合不得汇总成一个平均数。

另外单独报告 `service_qualified_capacity`：连续物理复用率不低于 80%、吞吐不低于同场景 APC 的
85%、mean TTFT 不高于 APC 的 150% 时，连续通过的最大 WSS。它用于描述服务质量约束，不能替代
跨请求有效上下文扩展倍数，也不能把未过门槛误写成“没有扩展”。

## 容量与请求轴

每个 tier profile 保留 10 个注册容量锚点，正式运行使用最大锚点生成一条长 trace，并在 scored windows
内逐步增加实际可复用工作集：

| tier profile | 10 点容量轴 |
|---|---|
| `tier-b16-g160-c192-s224` | `144, 160, 176, 336, 352, 368, 560, 576, 592, 704` |
| `tier-b16-g512-c1024-s2048` | `480, 512, 544, 1472, 1536, 1600, 3456, 3584, 3712, 3840` |

`at` 点是注册 anchor；anchor 是几何标签，不是结果。容量边界只由每个系统同一条长 trace 的连续窗口资格得到。

其他注册轴为：

- `context_limit`：由 tier profile 的可行性表约束；
- `trace_request_count`：`160 / 800 / 1600 / 2400 / 3000`；
- `pressure_intensity`：`0.5 / 1.0 / 2.0`。

`160` 只用于 smoke 和退化诊断，不能进入正式 scorecard；`>=800` 才是 `reportable`。800 请求的注册窗口
分为 170 warmup、560 score、70 cooldown；score IDs 来自 manifest，而不是按输出行号推断。矩阵 driver 在一个
固定轴组合内按 `saver → lmcache → native → vllm_apc` 跑完每个场景；完整 8+2 为 40 个长 run。

全局 arrival offset、warmup/score/cooldown 窗口和 phase barrier 都属于 canonical manifest；窗口不能重置
trace 时钟。只有 manifest 绑定的 score request IDs 进入 headline 物理指标。

## 生成与运行

生成一个可审计的 8+2 canonical bundle：

```bash
python -m experiments.workload_generation \
  --catalog all \
  --model-path /path/to/model \
  --tier-profile tier-b16-g160-c192-s224 \
  --context-limit 8192 \
  --trace-request-count 800 \
  --pressure-intensity 1 \
  --format canonical \
  --output-dir /path/to/workloads
```

正式矩阵由唯一 driver 编排；以下命令的参数与当前 `--help` 一致：

```bash
python -m experiments.run_business_benchmark \
  --model-path /path/to/model \
  --output-root /path/to/business-matrix \
  --tier-profile tier-b16-g160-c192-s224 \
  --context-limit 8192 \
  --trace-request-count 800 \
  --pressure-intensity 1 \
  --logical-block-bytes 2359296
```

`--catalog` 和 `--arm` 可重复以运行注册子集；省略时分别选择完整 8+2 与
`saver/lmcache/native/vllm_apc`。输出根目录必须在仓库外。探索运行记录 commit/dirty，正式发布结果
绑定明确版本。矩阵完成后才生成 `scorecard.json`；中断恢复必须保留完整结果目录；恢复时直接核对
场景、arm、profile、完成状态及原始工件。上述 `2359296` 是正式
Qwen3-4B、BF16、16-token block 的单个完整逻辑 KV block 字节数；更换模型配置时重新计算。
