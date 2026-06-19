# 2026-06-18：Trace 格式重构为 LMCache 兼容 + Beam Search 场景

## 基本信息

- 日期：2026-06-18
- 使用者：沈茜琳
- AI工具：Claude Code (Anthropic Claude)
- 模型：deepseek-v4-pro

## 使用场景

在已有 trace 场景模块的基础上，队员要求：(1) 将 trace 数据格式改为 LMCache `lookup_hashes_*.jsonl` 兼容的结构，使用链式前缀 chunk hash；(2) 新增 Beam Search 解码场景。队员提供了 `lmcache_lookup_hash_data_format.md` 作为格式参考，要求保留已有的 5 种场景。

## 关键交互摘要

队员给出了明确的三步指令，AI 工具按顺序执行：

1. **格式分析** — AI 读取 `lmcache_lookup_hash_data_format.md`（LMCache 源码中 `lookup_hash.py`/`token_hasher.py`/`lookup.py` 的实际字段规范），理解链式前缀 hash 的精确语义（`chunk_i_hash = H(chunk_{i-1}_hash, token_ids[chunk_i])`），确认仅完整 chunk（整除 `chunk_size`）参与 hash，尾部不满一个 chunk 的 token 不产生 hash。

2. **格式迁移** — AI 设计 content_id 段模型替换旧的事件驱动模型：
   - 每个逻辑内容片段（system prompt、query、response 等）分配全局唯一 `content_id`
   - `SHA-256(prev_hash | content_id | chunk_idx)` 产生链式前缀 chunk hash
   - 多请求共享 content_id → hash 碰撞 → 引擎自动检测前缀命中
   - `records_to_requests()` 替换 `events_to_requests()`，保留向后兼容别名
   - 更新 TraceWriter/TraceReader、CLI 统计输出、所有 5 个示例文件

3. **引擎升级** — AI 重构 `_do_prefill` 实现前缀缓存命中检测：逐 chunk 检查 `chunk_hash → block_id` 映射，命中且 block 仍在层级中则复用；decode 阶段也使用 chunk_hashes 为 decode block 注册 hash 映射。`MetricsCollector` 新增 `prefix_hits`/`prefix_misses` 计数。

4. **Beam Search 场景** — AI 设计了 4 类 beam（survivor/pruned/branch）的 content_id 分配方案：
   - 同 session 所有 beam 共享 prompt content_id → prompt 前缀命中
   - 分支 beam 共享父 beam 的 decode content_id → 跨代 decode 前缀命中
   - `decode_segments` 参数扩展 `_make_record` 将 decode hash 写入记录
   - 修复了引擎中 decode block hash 索引的 off-by-one 错误

## AI辅助成果

### 新增文件

- `docs/progress/004-lmcache-trace-refactor.md` — 本次更新的进度记录
- `docs/ai-usage/2026-06-18-trace-refactor.md` — 本文件
- `examples/traces/beam_search.jsonl` — Beam Search 示例 trace（15 条记录）

### 修改文件

- `src/simulator/workload/traces.py` — 重构：
  - 新增 `_chain_hash()`、`_segments_to_hashes()`、`_make_record()`（含 `decode_segments` 参数）
  - 重构 5 个生成器为 content_id 段模型
  - 新增 `generate_beam_search()` 生成器 + `TraceMeta`
  - `records_to_requests()` 替换 `events_to_requests()`，保留别名
  - 更新 `compute_trace_stats()` 为 chunk 统计
  - 更新模块文档
- `src/simulator/workload/trace.py` — TraceWriter/TraceReader 适配记录格式
- `src/simulator/core/request.py` — 新增 `chunk_hashes: List[str]`
- `src/simulator/core/block.py` — 新增 `chunk_hash: Optional[str]`
- `src/simulator/core/engine.py` — 新增 `_hash_to_block` 映射、重构 `_do_prefill`、decode 阶段 hash 注册、驱逐时 hash 清理
- `src/simulator/metrics/collector.py` — 新增 `prefix_hits`/`prefix_misses` 及 `prefix_cache` 汇总
- `src/simulator/cli.py` — 更新 trace 统计输出、新增 7 个 beam search CLI 参数
- `src/simulator/workload/__init__.py` — 新增 `records_to_requests` 导出
- `examples/traces/*.jsonl` — 全部 6 个重新生成
- `README.md` — 更新 Trace 场景章节

### 验证结果

- 6 种场景全部通过 CLI 端到端测试
- 多轮对话：Turn 1 与 Turn 0 的前 36 个 chunk hash 完全一致 ✅
- Beam Search：同 session 内 prompt 跨 5 个 beam 共享 + 分支 beam 共享父 beam decode prefix ✅
- Beam Search prefix 命中率 80%，GPU 压力下（32 blocks）正确产生 CPU spillover (72%)
- 旧格式向后兼容：`events_to_requests` 别名可用，非 trace 工作负载路径不受影响

## 人工复核要求

- Beam Search 默认参数（`prune_ratio=0.5`、`prune_at_step=16`）需与实际 beam search 应用（如 Whisper 语音识别、NMT 翻译）的典型参数校准
- `sliding_window` 场景目前请求间 content_id 不重叠（前缀复用率 0%），可选择让不同请求的 pool 范围重叠以产生复用
- 链式 hash 使用 SHA-256 而非 LMCache 实际的 blake3/sha256_cbor，hash 值不兼容真实部署但语义等价
- 新 trace JSONL 格式与旧格式不兼容，如果有外部依赖旧格式的工具需要更新

## 第三方内容检查

本次实现全部为原创代码。Hash 算法使用 Python 标准库 `hashlib.sha256`。`dtypes`/`shapes` 字段格式参考 LMCache `lookup_hash.py` 源码（Apache 2.0 许可），仅借鉴字段 schema 结构，未复制源码。场景描述（多轮对话、RAG、Agent 等）基于公开的 LLM 推理架构知识，非来源于特定论文或代码。
