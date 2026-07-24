# Trace 场景设计说明 — KV Cache 模拟器

## 总览

历史模拟器曾内置 **5 种标准 Trace 场景**，覆盖 LLM 推理中的典型访问模式。
每种场景对应一个真实的生产环境用例，用于评测不同缓存策略的优劣。

> 本文对应的`src/simulator/`、示例trace和CLI已经从活跃树退休，以下命令仅用于理解历史
> 设计，不可在当前仓库直接执行。当前trace合同见`experiments/traces/README.md`。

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
| **Zipf 压力测试** | RAG 长尾、社交热榜 | 极倾斜：少数 block 占多数访问 | 低 | 冷访问冲刷热 block | LRU vs LFU vs FIFO |
| **Beam Search 生成** | 机器翻译 / 语音识别的 beam search 解码 | 多 beam 共享 prompt + 剪枝 | 高（prompt 被所有 beam 共享） | 无法区分剪枝的短期 block 与幸存的长效 block | LRU vs LFU vs Greedy |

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
| `response_tokens` | 256 | 每轮模型回复平均长度 |
| `response_tokens_std` | 0.3 | 回复长度相对标准差（0=固定, 0.3=±30%） |
| `arrival_interval` | 10 | 轮次间间隔（steps） |

**Cache 压力机制：**

- 每轮 prompt 包含全部历史，长度随轮次线性增长
- Decode 每步访问所有历史 block，工作集持续膨胀
- 多 session 交错产生缓存竞争
- 当工作集超出 GPU 容量时，早期 block 被级联驱逐到 CPU/NVMe

**LRU 缺陷：**

在"每步访问全部 block"的均匀模式下，LRU ≈ FIFO。
轮次较深时早期对话历史被批量驱逐，如果模型引用早期内容，将产生大量 NVMe 命中甚至 miss。

**使用示例：**

```bash
# 多个 session 各多轮，GPU 容量有限 → 强制驱逐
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

**Cache 压力机制：**

- 文档 block 占用绝大多数 GPU 容量
- 每次 decode 访问全部 block（文档+query），与后续请求的文档 block 竞争
- 文档 block 被所有请求访问 → 理论上高复用，但 LRU 不感知

**LRU 缺陷：**

LRU 按"最近访问时间"排序。当当前请求 decode 访问自己的 query block 时，
LRU 把 query block 提到 MRU 端 → 文档 block 滑向 LRU 端 → 被逐出。
后续请求的 prefill 发现文档 block 在 CPU → 慢速读取。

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
| `num_sessions` | 3 | 并发 Agent 会话数 |
| `turns` | 6 | 每会话工具调用轮次 |
| `system_prompt_tokens` | 1024 | System prompt 长度 |
| `tool_desc_tokens` | 2048 | 工具描述总长度 |
| `query_tokens` | 128 | 每轮用户输入 |
| `tool_result_tokens` | 512 | 每轮工具执行结果 |
| `response_tokens` | 256 | 工具调用阶段模型输出 |
| `post_tool_tokens` | 128 | 工具结果处理后输出 |
| `arrival_interval` | 15 | 轮次间隔 |

**Cache 压力机制：**

- 固定前缀（system prompt + 工具描述）长期驻留
- 每轮工具结果追加，历史不断增长
- 固定前缀 block 被持续访问（"永久热"），工具结果 block 只在生成后的一轮内活跃
- 多 agent 并发争抢 GPU 容量，固定前缀更容易被逐出

> 注意：单 session 下固定前缀不易被逐出，因为每次访问间隔短。
> 建议保持默认并发数（3）以获得有意义的 LRU 对比。

**LRU 缺陷：**

LRU 无法区分"永久热"（固定前缀）和"一次性热"（工具结果）。
工具结果 block 在生成时被反复访问，被 LRU 提升到 MRU 端，
将固定前缀挤出 GPU。下一轮开始时固定前缀需要从 CPU 重新加载。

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

### 4. Zipf 压力测试 (`zipf_stress`)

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

**Cache 压力机制：**

- 热 block 被高频访问 → 倾向于驻留 GPU
- 冷 block 被低频访问 → 每次访问后短暂进入 GPU 即被逐出
- alpha 越小分布越倾斜，缓存行为趋向"缓存热 block + 冷 block 穿透"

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
```

---

### 5. Beam Search 生成 (`beam_search`)

**参数：**

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `num_sessions` | 3 | 独立的 beam search 会话数 |
| `num_beams` | 4 | 每会话 beam 数量 |
| `prompt_tokens` | 512 | 共享 prompt 长度 |
| `beam_steps` | 64 | 幸存 beam 的解码步数 |
| `prune_ratio` | 0.5 | 被剪枝的 beam 比例 |
| `prune_at_step` | 16 | 剪枝发生的步数 |
| `branch_beams` | 1 | 剪枝后从幸存 beam 分支的 beam 数 |
| `arrival_interval` | 80 | 会话间到达间隔 |

**Cache 压力机制：**

- Prompt block 被所有 beam 共享 → 极热
- 幸存 beam 的 decode block 访问完整 beam_steps 步 → 持续热
- 剪枝 beam 的 decode block 仅在有限步内活跃 → 一次性热，污染 cache
- Branch beam 会额外增加新的 decode block

**LRU 缺陷：**

LRU 无法区分剪枝 beam 的 decode block（仅在剪枝前活跃）和
幸存 beam 的早期 decode block（全程需要）。
剪枝 beam 的 block 在活跃期内与幸存 beam 的 block 获得相同 LRU 热度，
将长期需要的 block 挤出 GPU。

> **注意（时序压缩）：** 真实 beam search 中所有 beam 逐步并行解码。
> trace 中所有 beam 同时到达，引擎通过渐进式 block 分配模拟解码过程。
> 最终 cache 压力相似，但中间时间线略有压缩，对 LRU 评估影响有限。

**使用示例：**

```bash
# 默认参数运行
python -m src.simulator.cli \
  --trace-type beam_search \
  --num-beams 4 --prune-ratio 0.5 \
  --gpu-blocks 32 --eviction lru -v

# 对比 LFU 是否更抗剪枝污染
python -m src.simulator.cli \
  --trace-type beam_search \
  --num-beams 4 --prune-ratio 0.5 \
  --gpu-blocks 32 --eviction lfu -v
```

---

## 设计原理

### Trace 记录格式

每条 trace 记录是一个 JSON 行（JSONL），使用 LMCache-compatible 格式：

```json
{"timestamp": 0.0, "request_id": "session-00-turn-00", "model_name": "default",
 "chunk_size": 16, "seq_len": 576, "output_len": 256,
 "dtypes": ["fp16"], "shapes": [[1, 32, 128]],
 "chunk_hashes": ["a1b2c3...", "d4e5f6..."]}
```

各字段含义：

| 字段 | 含义 |
|------|------|
| `timestamp` | 到达时间（simulation step） |
| `request_id` | 请求唯一标识 |
| `model_name` | 对应的模型名称 |
| `chunk_size` | 每个 chunk 的 token 数量（即 block_size） |
| `seq_len` | 请求的 prompt 总 token 数 |
| `output_len` | decode 步数 |
| `dtypes` | 数据类型（如 `["fp16"]`） |
| `shapes` | KV tensor 形状 |
| `chunk_hashes` | LMCache chain-prefix SHA-256 哈希列表，用于 prefix cache 命中检测 |

`chunk_hashes` 的链式前缀特性确保两个请求共享相同内容前缀时，在共享部分产生相同的哈希值，使引擎在 prefill 阶段可以检测并复用已有 block。

### 为何用 block 级而非 token 级

1. **仿真层对齐**：模拟器在 block 粒度工作（分配、驱逐、迁移、预取）
2. **通用性**：trace 可来自真实推理框架（vLLM/SGLang patched 导出）或合成生成器
3. **体积适中**：典型 trace 包含数百至数千条记录，远小于 token 级 trace
4. **语义完备**：decode 访问模式（每步访问全部历史 block）准确反映了 attention 机制

### 工作负载对比方式

```bash
# 同一 trace 不同策略（公平对比）
python -m src.simulator.cli --trace-type multi_turn_dialogue --eviction lru -v --output lru.json
python -m src.simulator.cli --trace-type multi_turn_dialogue --eviction lfu -v --output lfu.json

# 同一 trace 不同层级容量（容量规划）
python -m src.simulator.cli --trace-type zipf_stress --gpu-blocks 64 -v
python -m src.simulator.cli --trace-type zipf_stress --gpu-blocks 128 -v
python -m src.simulator.cli --trace-type zipf_stress --gpu-blocks 256 -v

# 不同 trace 同一策略（场景覆盖）
python -m src.simulator.cli --trace-type rag_long_doc --eviction lru -v
python -m src.simulator.cli --trace-type agent_tool_call --eviction lru -v
```

---

## 参考

- 历史Trace I/O：`src/simulator/workload/trace.py`（已退休）
- 历史场景生成器：`src/simulator/workload/traces.py`（已退休）
- 历史示例目录：`examples/traces/`（已退休）
- 场景图: [docs/trace-figures.md](trace-figures.md)
