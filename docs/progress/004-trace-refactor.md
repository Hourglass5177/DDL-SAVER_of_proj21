# 004：Trace 格式重构为 类 LMCache 格式 + Beam Search 场景

- 日期：2026-06-18
- 阶段：模拟平台成型（阶段1）— 工作负载升级

## 完成内容

### A. Trace 格式重构（参考 LMCache lookup-hash ）

将 trace 数据模型从**事件驱动型**（prefill/decode/finish 三步事件）重构为 **类LMCache 的单记录格式**（每次请求一条记录，链式前缀 chunk hash）：

**旧格式**（事件型，多行/请求）：
```json
{"type": "prefill", "step": 1, "request_id": "s0-t0", "block_ids": [0..35], "prompt_len": 576, "output_len": 64}
{"type": "decode", "step": 2, "request_id": "s0-t0", "block_ids": [0..35]}
...
{"type": "finish", "step": 65, "request_id": "s0-t0"}
```

**新格式**（参考LMCache ，一行/请求）：
```json
{
  "timestamp": 1.0,
  "request_id": "session-00-turn-00",
  "model_name": "qwen2.5-1.5b",
  "chunk_size": 16,
  "seq_len": 576,
  "prompt_tokens": 576,
  "output_len": 256,
  "dtypes": ["fp16"],
  "shapes": [[28, 16, 128]],
  "chunk_hashes": ["0x85759b38...", "0x51937539...", ...]
}
```

- 实现链式前缀 hash 工具（`_chain_hash`、`_segments_to_hashes`）：SHA-256，每个 chunk hash = H(前一个 hash, content_id, chunk_idx)，保证相同前缀 → 相同 chunk_hashes
- 重构 5 种场景生成器为 content_id 段模型：每个逻辑内容块分配唯一 `content_id`，多请求共享 content_id → hash 碰撞 → 前缀命中
- 新增 `records_to_requests()` 替换 `events_to_requests()`，保留向后兼容别名
- 更新 `compute_trace_stats()` 输出 chunk 复用率、前缀复用率
- 更新 `TraceWriter`/`TraceReader` 为记录格式
- 更新 CLI trace 统计输出（`_print_trace_stats`）
- 重新生成 5 个示例 trace 文件（`examples/traces/*.jsonl`）

### B. 引擎前缀缓存命中检测

- `KVBlock` 新增 `chunk_hash` 字段
- `Request` 新增 `chunk_hashes: List[str]` 字段
- `SimulationEngine` 新增 `_hash_to_block: Dict[str, int]` 映射表
- `_do_prefill` 重构：逐 chunk 检查 hash→block 映射，hash 命中且 block 仍在层级中 → 前缀命中（复用 block），否则分配新 block 并注册映射
- Decode 阶段也使用 chunk_hashes：`_process_decode_step` 中分配新 decode block 时按 `token_start // block_size` 索引 chunk_hashes
- Block 从层级中完全驱逐时清除 `_hash_to_block` 映射
- `MetricsCollector` 新增 `prefix_hits`/`prefix_misses` 计数和 `prefix_cache` 汇总

### C. Beam Search 场景（第 6 种 Trace）

新增 `generate_beam_search` 生成器，模拟 LLM beam search 解码：

- **内容模型**：每 session 一个共享 prompt + `k` 条 beam (survivor/pruned) + 分支 beam
- **Survivor beam**：完整 `beam_steps` 步解码
- **Pruned beam**：在 `prune_at_step` 步被剪枝，输出短
- **Branch beam**：从 survivor 分支，共享 prompt + 父 beam 的早期 decode token，然后独立解码
- **decode_segments**：`_make_record` 支持可选的 `decode_segments` 参数，将 decode chunk hash 也写入记录，使得分支 beam 能检测父 beam decode block 的命中

参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `num_sessions` | 3 | 独立 beam search 会话数 |
| `num_beams` | 4 | 每会话 beam 数 (k) |
| `prompt_tokens` | 512 | 共享 prompt 长度 |
| `beam_steps` | 64 | 幸存 beam 解码步数 |
| `prune_ratio` | 0.5 | 被剪枝的 beam 比例 |
| `prune_at_step` | 16 | 剪枝发生步数 |
| `branch_beams` | 1 | 从幸存 beam 分支的新 beam 数 |
| `arrival_interval` | 80 | 会话间隔 |

### D. 场景一览（更新）

| # | 场景 | 核心机制 | 前缀复用 |
|---|------|---------|---------|
| 1 | 多轮对话 | 上下文持续膨胀，工作集远超 GPU 容量 | 轮次间共享历史 |
| 2 | RAG 长文档 | 多请求共享长文档 prefix | 文档 prefix 跨请求复用 |
| 3 | Agent 工具调用 | 固定 sys+tool_desc prefix + 工具结果追加 | 固定 prefix 跨轮复用 |
| 4 | 滑动窗口+回溯 | 局部热点移动 + 偶发早期回溯 | 窗口内复用 |
| 5 | Zipf 压力测试 | 重尾分布，冷访问冲刷热 block | 热 block 跨请求复用 |
| **6** | **Beam Search** | **多 beam 并行解码 + 剪枝 + 分支** | **prompt 跨 beam 复用 + 分支跨代复用** |

## 关键设计选择

- **content_id 段模型**：每个唯一内容片段分配全局递增 content_id，相同 content_id → 相同 chunk hash → 引擎自动检测前缀命中；无需显式声明 "此请求与彼请求共享前缀"
- **链式前缀 hash**：与 LMCache 的 `TokenHasher.compute_chunk_hashes` 语义完全一致（`chunk_i_hash = H(chunk_{i-1}_hash, token_ids[chunk_i])`），保证只有前面所有 chunk 都相同，后续 hash 才匹配
- **decode chunk hash**：`decode_segments` 参数允许记录包含 decode token 的 hash，beam search 分支能检测父 beam decode block 的缓存命中
- **prompt_tokens 字段**：显式区分 prompt 长度和总 seq_len，避免启发式推断

## 验证结果

- 6 种场景全部通过端到端引擎集成测试
- Beam search 前缀复用率 80%（同 session 内 prompt 共享 + 分支复用父 beam decode）
- 旧格式向后兼容（`events_to_requests` 别名保留）
- 非 trace 工作负载路径不受影响

## 已知限制

- `sliding_window` 的请求间不共享 content_id，前缀复用率 0%（可设计为有重叠的 pool 范围以产生复用）
- Beam search 的分支 beam 在父 beam decode block 创建的同一步到达时会有 1 步延迟（引擎先处理到达再处理 decode）
- 旧 trace 文件的 `PREFILL`/`DECODE`/`FINISH` 常量已移除，旧格式 JSONL 文件需要重新生成
