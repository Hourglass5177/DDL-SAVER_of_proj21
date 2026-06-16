# Trace 场景设计说明 — KV Cache 模拟器

## 总览

模拟器内置 **5 种标准 Trace 场景**，覆盖 LLM 推理中的主流访问模式。
每种场景对应一个真实的生产环境用例，用于评测不同缓存策略的优劣。

```bash
# 列出所有可用场景
python -m src.simulator.cli --list-traces

# 生成并模拟某个场景
python -m src.simulator.cli --trace-type multi_turn_dialogue --turns 12 --eviction lru

# 只生成 trace 文件（不模拟）
python -m src.simulator.cli --trace-type rag_long_doc --trace-output rag.jsonl --trace-generate-only
```

---

## 场景对比表

| 场景 | 对应真实场景 | 工作集特征 | 跨请求共享度 | 暴露的 LRU 缺陷 | 建议对比策略 |
|------|------------|-----------|------------|----------------|------------|
| **多轮对话** | ChatGPT/Claude 连续对话 | 单调用问题，工作集不断膨胀 | 低（同一 session 内共享系统 prompt） | LRU≈FIFO，早期历史被批量驱逐 | LRU vs LFU vs Greedy |
| **RAG 长文档** | 多用户对同一文档提问 | 大固定 prefix + 小变化 suffix | 高（文档 block 被所有请求访问） | LRU 无法感知跨请求共享热度 | LRU vs Adaptive vs Greedy |
| **Agent 工具调用** | 多步 Agent 工作流 | 固定系统 prompt + 增长的工具历史 | 中（固定 prefix 频繁复用） | 无法区分"永久热"与"一次性热" | LRU vs LFU vs NoMigration |
| **滑动窗口+回溯** | 长文档问答中偶尔引用早期内容 | 窗口内热点移动 + 偶发远距离访问 | 低 | **LRU 最经典失败场景**，回溯 block 被提前逐出 | LRU vs LFU vs LazyDemotion |
| **Zipf 压力测试** | RAG 长尾、社交热榜 | 极倾斜：20% block 占 80% 访问 | 低 | 冷访问冲刷热 block | LRU vs LFU vs FIFO |

---

## 场景详解

### 1. 多轮对话 (`multi_turn_dialogue`)

**参数：**

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `num_sessions` | 2 | 并发对话会话数 |
| `turns` | 8 | 每会话对话轮次 |
| `system_prompt_tokens` | 512 | System prompt 长度 |
| `query_tokens` | 64 | 每轮用户输入长度 |
| `response_tokens` | 256 | 每轮模型回复长度 |
| `arrival_interval` | 10 | 轮次间间隔（steps） |

**访问模式：**

```
Session 0: |--Turn 0 (prompt=512+64, out=256)--||--gap--||--Turn 1 (prompt=512+64+256+64, out=256)--|...
Session 1:     |--Turn 0 (prompt=512+64)...                                          |--Turn 1...
```

**Cache 压力机制：**

- 每轮 prompt 包含全部历史，长度随轮次线性增长
- Decode 每步访问所有历史 block，工作集持续膨胀
- 多 session 交错产生缓存竞争
- 当工作集超出 GPU 容量时，早期 block 被级联驱逐到 CPU/NVMe

**LRU 缺陷：**

在"每步访问全部 block"的均匀模式下，LRU ≈ FIFO。
轮次较深（>5轮）时，早期对话历史被批量驱逐，如果模型引用早期内容
（例如"你之前提到过..."），将产生大量 NVMe 命中甚至 miss。

**使用示例：**

```bash
# 2个session各10轮，GPU只有64个block → 强制驱逐
python -m src.simulator.cli \
  --trace-type multi_turn_dialogue \
  --turns 10 --num-sessions 2 \
  --gpu-blocks 64 --eviction lru -v

# 对比 LFU
python -m src.simulator.cli \
  --trace-type multi_turn_dialogue \
  --turns 10 --num-sessions 2 \
  --gpu-blocks 64 --eviction lfu -v
```

---

### 2. RAG 长文档 (`rag_long_doc`)

**参数：**

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `doc_tokens` | 8192 | 共享文档长度 |
| `num_queries` | 16 | 查询数量 |
| `query_tokens` | 64 | 每查询长度 |
| `response_tokens` | 128 | 每回复长度 |
| `arrival_interval` | 5 | 请求间隔 |

**访问模式：**

```
Query 0: |--prefill(doc+Q0, 8320t)--decode(A0, 128 steps)--|
Query 1:   |--prefill(doc+Q1, 8320t)--decode(A1, 128 steps)--|
Query 2:     |--prefill(doc+Q2, 8320t)--decode(A2, 128 steps)--|
...
```

所有请求的 prompt 共享同一篇长文档（doc_tokens）前缀。

**Cache 压力机制：**

- 文档 block 占用绝大多数 GPU 容量（doc_tokens=8192 → 512 blocks at block_size=16）
- 每次 decode 访问全部 block（文档+query），与后续请求的文档 block 竞争
- 文档 block 被所有请求访问 → 理论上高复用，但 LRU 不感知

**LRU 缺陷：**

LRU 按"最近访问时间"排序。当 Query N 的 decode 访问自己的 query block 时，
LRU 把 query block 提到 MRU 端 → 文档 block 滑向 LRU 端 → 被逐出。
Query N+1 的 prefill 发现文档 block 在 CPU → 慢速读取。
理想策略应保持共享文档 block 在 GPU，仅让 query block 竞争剩余空间。

**使用示例：**

```bash
# RAG 场景对比 AlwaysGPU 和 Adaptive 放置策略
python -m src.simulator.cli \
  --trace-type rag_long_doc \
  --num-queries 20 --doc-tokens 4096 \
  --gpu-blocks 256 --placement always-gpu -v

python -m src.simulator.cli \
  --trace-type rag_long_doc \
  --num-queries 20 --doc-tokens 4096 \
  --gpu-blocks 256 --placement adaptive -v
```

---

### 3. Agent 工具调用 (`agent_tool_call`)

**参数：**

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `num_sessions` | 1 | 并发 Agent 会话数 |
| `turns` | 6 | 每会话工具调用轮次 |
| `system_prompt_tokens` | 1024 | System prompt 长度 |
| `tool_desc_tokens` | 2048 | 工具描述总长度 |
| `query_tokens` | 128 | 每轮用户输入 |
| `tool_result_tokens` | 512 | 每轮工具执行结果 |
| `response_tokens` | 256 | 工具调用阶段模型输出 |
| `post_tool_tokens` | 128 | 工具结果处理后输出 |
| `arrival_interval` | 15 | 轮次间隔 |

**访问模式：**

```
Turn 0: |--[sys(1K)+tools(2K)+query(128)] → reasoning(256) → tool result appended(512)--|
Turn 1: |--[sys+tools+prev_Q&A+new_query] → reasoning + tool result--|
...
```

每轮分为两个 phase：
- Phase 1：接收用户输入，生成工具调用（reasoning）
- Phase 2：工具结果追加到上下文，生成最终回复

**Cache 压力机制：**

- 固定前缀（system prompt + 工具描述）约 3K tokens → 长期驻留
- 每轮工具结果（512t）追加，历史不断增长
- 固定前缀 block 被持续访问（"永久热"），工具结果 block 只在生成后的一轮内活跃

**LRU 缺陷：**

LRU 无法区分"永久热"（固定前缀）和"一次性热"（工具结果）。
工具结果 block 在生成时被反复访问，被 LRU 提升到 MRU 端，
将固定前缀挤出 GPU。下一轮开始时固定前缀需要从 CPU 重新加载。
理想策略应保留固定前缀的常驻配额。

**使用示例：**

```bash
# Agent 场景测试不同迁移策略
python -m src.simulator.cli \
  --trace-type agent_tool_call \
  --turns 8 --gpu-blocks 192 \
  --migration promote-on-access -v

python -m src.simulator.cli \
  --trace-type agent_tool_call \
  --turns 8 --gpu-blocks 192 \
  --migration lazy-demotion -v
```

---

### 4. 滑动窗口 + 回溯 (`sliding_window`)

**参数：**

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `num_requests` | 3 | 并发请求数 |
| `window_blocks` | 64 | 热点窗口大小 |
| `window_stride` | 1 | 窗口步进 |
| `total_blocks_pool` | 512 | 总 block 池 |
| `baseline_output` | 128 | 每请求 decode 步数 |
| `recall_probability` | 0.05 | 回溯概率 |
| `arrival_interval` | 20 | 请求间隔 |

**访问模式：**

```
Step 0-63:   窗口→blocks [0..63],     全部在热点内
Step 64-127:  窗口→blocks [64..127],    blocks [0..63]开始变冷
Step 128-191: 窗口→blocks [128..191],   偶发回溯检查 block 5, 42
Step 192-255: 窗口→blocks [192..255],   更多回溯...
```

回溯事件：以 `recall_probability` 概率在 decode 中混入窗口外的旧 block。

**Cache 压力机制：**

- 窗口持续滑动 → 旧 block 逐渐变冷并最终被逐出
- 回溯事件随机访问"冷"block → 如果已被逐出则产生 miss
- 窗口大小 (`window_blocks`) 应设置为 **略大于 GPU 容量** 以产生驱逐

**LRU 缺陷（最明显的失败场景）：**

这是 LRU 最经典的失败模式。LRU 会持续逐出窗口外的 block，
回溯发生时这些 block 已在 NVMe 或已丢失。
一个带长期记忆的策略（如 LFU + 保留池）可以降低回溯延迟。

**使用示例：**

```bash
# 关键测试：GPU容量 48 blocks，窗口 64 → 强制溢出
python -m src.simulator.cli \
  --trace-type sliding_window \
  --window-blocks 64 --total-blocks-pool 200 \
  --recall-probability 0.08 \
  --gpu-blocks 48 --eviction lru -v

# 对比结果：LRU vs LFU
python -m src.simulator.cli \
  --trace-type sliding_window \
  --window-blocks 64 --total-blocks-pool 200 \
  --recall-probability 0.08 \
  --gpu-blocks 48 --eviction lfu -v
```

---

### 5. Zipf 压力测试 (`zipf_stress`)

**参数：**

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `num_requests` | 200 | 请求总数 |
| `num_hot_blocks` | 100 | 热 block 池大小 |
| `num_cold_blocks` | 4900 | 冷 block 池大小 |
| `blocks_per_request` | 32 | 每请求 block 数 |
| `output_len` | 64 | 每请求 decode 步数 |
| `alpha` | 1.2 | Zipf 参数（越小越集中） |
| `arrival_rate` | 3.0 | Poisson 到达率 |

**访问模式：**

```
Block 访问频率分布（α=1.2）：
  Top 10% block → ~60% 访问
  Top 20% block → ~80% 访问
  Bottom 50% block → ~5% 访问
```

每请求从 Zipf 分布中采样 `blocks_per_request` 个 block 作为 prompt 内容。
每 decode 步访问全部 prompt block。

**Cache 压力机制：**

- 热 block 被高频访问 → 倾向于驻留 GPU
- 冷 block 被低频访问 → 每次访问后短暂进入 GPU 即被逐出
- 当 α ≤ 1.0 时分布极度倾斜，缓存行为趋向"缓存热 block + 冷 block 穿透"

**LRU 缺陷：**

LRU 对单次冷访问敏感：一个冷 block 被访问后被提升到 MRU 端，
将真正的热 block 挤出 GPU。多个冷访问连续到来时，
可以系统性地"冲刷"掉热 block，造成缓存污染。
LFU 或基于频率的策略在此场景下表现更好。

**使用示例：**

```bash
# 标准压力测试
python -m src.simulator.cli \
  --trace-type zipf_stress \
  --num-requests 500 --alpha 1.2 \
  --eviction lru -v

# 对比 LFU 是否更抗污染
python -m src.simulator.cli \
  --trace-type zipf_stress \
  --num-requests 500 --alpha 1.2 \
  --eviction lfu -v

# 极端场景：α=0.8 更集中
python -m src.simulator.cli \
  --trace-type zipf_stress \
  --num-requests 500 --alpha 0.8 --num-hot-blocks 50 \
  --gpu-blocks 32 --eviction lru -v
```

---

## LRU 缺陷暴露指南

以下配置组合可稳定暴露各种策略的差异：

### 最稳定的 LRU 失败实验

```bash
# 滑动窗口 + 回溯 → LRU 失败最明显
# GPU=48, 窗口=64, 回溯=10%
python -m src.simulator.cli \
  --trace-type sliding_window \
  --num-requests 2 \
  --window-blocks 64 \
  --total-blocks-pool 200 \
  --recall-probability 0.10 \
  --baseline-output 150 \
  --gpu-blocks 48 \
  --eviction lru \
  -v --output /tmp/lru_results.json --csv /tmp/lru_timeline.csv

python -m src.simulator.cli \
  --trace-type sliding_window \
  --num-requests 2 \
  --window-blocks 64 \
  --total-blocks-pool 200 \
  --recall-probability 0.10 \
  --baseline-output 150 \
  --gpu-blocks 48 \
  --eviction lfu \
  -v --output /tmp/lfu_results.json --csv /tmp/lfu_timeline.csv
```

### RAG 场景 LRU 不足

```bash
# GPU=128, 文档=4096t (256 blocks) → 文档+一个query就超GPU
python -m src.simulator.cli \
  --trace-type rag_long_doc \
  --num-queries 30 \
  --doc-tokens 4096 \
  --gpu-blocks 128 \
  --response-tokens 64 \
  --eviction lru -v

python -m src.simulator.cli \
  --trace-type rag_long_doc \
  --num-queries 30 \
  --doc-tokens 4096 \
  --gpu-blocks 128 \
  --response-tokens 64 \
  --eviction greedy -v
```

---

## 设计原理

### Trace 事件格式

每条 trace 事件是一个 JSON 行（JSONL）：

```json
{"type": "prefill", "step": 0, "request_id": "...", "block_ids": [0,1,...], "prompt_len": 1024, "output_len": 256}
{"type": "decode",  "step": 1, "request_id": "...", "block_ids": [0,1,...]}
{"type": "finish",  "step": 257, "request_id": "..."}
```

- `prefill`: 请求到达，分配 block
- `decode`: 每 decode 一步，访问所有历史 block
- `finish`: 请求完成

### 为何用 block 级而非 token 级

1. **仿真层对齐**：模拟器在 block 粒度工作（分配、驱逐、迁移、预取）
2. **通用性**：trace 可来自真实推理框架（vLLM/SGLang patched 导出）或合成生成器
3. **体积适中**：典型 trace 500~5000 事件，远小于 token 级 trace
4. **语义完备**：decode 访问模式（每步访问全部历史 block）准确反映了 attention 机制

### 工作负载对比方式

```bash
# 方式 A: 同一 trace 不同策略（公平对比）
python -m src.simulator.cli --trace-type multi_turn_dialogue --eviction lru -v --output lru.json
python -m src.simulator.cli --trace-type multi_turn_dialogue --eviction lfu -v --output lfu.json

# 方式 B: 同一 trace 不同层级容量（容量规划）
python -m src.simulator.cli --trace-type zipf_stress --gpu-blocks 64 -v
python -m src.simulator.cli --trace-type zipf_stress --gpu-blocks 128 -v
python -m src.simulator.cli --trace-type zipf_stress --gpu-blocks 256 -v

# 方式 C: 不同 trace 同一策略（场景覆盖）
python -m src.simulator.cli --trace-type rag_long_doc --eviction lru -v
python -m src.simulator.cli --trace-type agent_tool_call --eviction lru -v
```

---

## 后续扩展

- **从真实 trace 反哺**：从 vLLM / LMCache benchmark 日志中提取 block 访问序列，
  通过 `read_trace_file()` 导入，驱动引擎验证策略在真实负载下的表现
- **新增场景**：批量推理（continuous batching）、speculative decoding 等
- **多模态 prefix**：图像 token 的 KV cache 行为
- **自定义 trace 组合**：支持多场景拼接，模拟混合负载

---

## 参考

- Trace I/O 实现: [src/simulator/workload/trace.py](../src/simulator/workload/trace.py)
- Trace 场景生成器: [src/simulator/workload/traces.py](../src/simulator/workload/traces.py)
- 示例 trace 文件: [examples/traces/](../examples/traces/)
