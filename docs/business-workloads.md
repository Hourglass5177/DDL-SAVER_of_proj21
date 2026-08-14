# 业务 workload v3

正式跨请求 benchmark 固定为 8 个业务场景与 2 个退化护栏；active-KV 是独立的单请求轨道，不进入
该 suite，也不与跨请求扩展倍数相乘。

| 类别 | 注册 ID | 主要复用形态 |
|---|---|---|
| 业务 | `longdoc` | 热/冷长文档的重复问答、摘要与抽取 |
| 业务 | `multi-doc-rag` | 稳定顺序、重排与冷热检索文档竞争 |
| 业务 | `multi-turn-rag` | 完整历史增长、检索替换与暂停返回 |
| 业务 | `long-chat` | 热会话、间歇会话、休眠与唤醒 |
| 业务 | `tool-agent` | 规划、等待、长工具输出、失败、重试与回滚 |
| 业务 | `coding-repository-agent` | 仓库读取、编辑、编译失败、回退与复测 |
| 业务 | `shared-prefix-fanout` | system/schema/few-shot 共享前缀及版本迁移 |
| 业务 | `mixed-production` | RAG、Agent、Coding 等并发混合与比例迁移 |
| 护栏 | `guardrail-symmetric` | 信息差很小、对 LRU 友好的对称复用 |
| 护栏 | `guardrail-seeded-no-reuse` | 无跨请求复用时的纯管理开销 |

旧 `scan-drift-return`、`reuse-probability-cost` 和 `tenant-burst-delayed-branch` 不再作为 headline
业务名称；其冷扫描、热点漂移、成本解耦、burst、等待与分支压力被注入上述多个业务拓扑。

## 实验轴

硬件 tier profile 与 workload working set 是两个独立轴。每个 tier profile 固定 GPU/CPU/SSD block
几何；working-set sweep 在 GPU、GPU+CPU、GPU+CPU+SSD 三个边界各包含 before/at/after，再包含一个
overflow 点，共 10 点。4 个 anchor 只是固定几何标签，是 sweep 的子集，不是容量结果。

其他注册轴为：

- `context_limit`；
- `trace_request_count = 160/800/1600/2400/3000`；
- `pressure_intensity = 0.5/1.0/2.0`。

160 请求只用于 smoke/退化诊断；正式可报告场景从 800 请求开始。生成器只接受显式可行组合，不能通过
缩短上下文或修改容量边界偷偷适配机器。

## 执行与计分

每行 `arrival_offset_ms` 是唯一权威的 trace-global 时间。window 可以设置 barrier，但 runner 固定一个
trace start，窗口开始时不能把 offset 重新归零。warmup、score、cooldown 都执行；只有 manifest 绑定的
score request IDs 进入命中率和外部 KV 访问延迟 headline。

每个场景的跨请求有效上下文边界由同一有序 sweep 上“从最小点起连续通过”的最大
`working_set_blocks` 得到。扩展倍数只在相同 catalog/tier/context/trace/pressure 内除以 LRU 边界；
不得跨场景平均，也不得由 manifest 的 static eligibility 自报通过。

生成完整 8+2 suite：

```bash
python -m experiments.workload_generation \
  --catalog all \
  --model-path /path/to/model \
  --working-set-blocks 576 \
  --context-limit 8192 \
  --trace-request-count 800 \
  --pressure-intensity 1 \
  --output-dir /path/to/bundle
```

公开入口只生成 v3；旧 point、request-rate、capacity flags 和 v1/v2 schema 已删除。
