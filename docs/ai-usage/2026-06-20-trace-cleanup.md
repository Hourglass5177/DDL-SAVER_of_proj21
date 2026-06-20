# 2026-06-20：Trace 场景清理 — 删除 sliding_window + 修复各场景设计问题

## 基本信息

- 日期：2026-06-20
- 使用者：沈茜琳
- AI工具：Claude Code (Anthropic Claude)
- 模型：deepseek-v4-pro

## 使用场景

队员在代码审查中发现 `sliding_window` 场景生成器存在严重设计问题：5 个参数（`window_blocks`、`window_stride`、`recall_probability`、`recall_span`、`total_blocks_pool`）定义了但完全没有参与实际 trace 生成，函数体仅将 `total_blocks_pool` 按请求数切分成不相交的片段，没有任何窗口滑动或偶发回溯逻辑。经分析，该场景文档描述的时序演进（单请求 decode 过程中窗口逐步前移）与 trace + simulator 以 request 为单位的架构不匹配，无法合理实现，队员直接要求删除该场景并检查其余场景是否存在类似设计问题。

## 关键交互摘要

### 1. sliding_window 设计分析

队员指出了 `generate_sliding_window` 的核心问题：

- 5 个参数形同虚设：窗口大小/步进/回溯概率/回溯距离/池大小均不参与生成
- 函数体仅做静态分片：`total_blocks_pool // num_requests` 再各请求一段不相交的 cid 范围
- 文档描述的逐 step 窗口滑动模式与 trace 格式的 request 级一次性 segments 不兼容
- 完全不重叠的 cid 分配导致前缀复用率为 0%
- 回溯机制不存在，LRU 缺陷（逐出窗口外 block 后回溯 miss）无法被触发

AI 分析结论：场景要对应的真实世界模式（用户注意力漂移 + 偶尔回溯）有现实价值，但文档把它描述成了"单请求 decode 中的窗口滑动"，和 trace format 以 request 为单位的架构不匹配。正确实现应该是把每次窗口位置映射为独立的 trace record，而不是在一个 record 内部做时序演进。当前架构下无法低成本修复，队员确认直接删除。

### 2. 其余场景设计审查

AI 逐一检查了剩余 5 个场景的生成逻辑、chain-prefix hash 正确性和 LRU 弱点可测试性：

| 场景 | 状态 | 发现的问题 |
|------|------|-----------|
| multi_turn_dialogue | ✅ 基本正确 | reply 长度固定无方差；`_CID_SYSTEM`/`_next_cids()` 死代码 |
| rag_long_doc | ✅ 正确 | 无问题 |
| agent_tool_call | ⚠️ 压力不足 | 默认 `num_sessions=1` 无并发，固定前缀不易被逐出 |
| zipf_stress | ⚠️ 需调参 | 默认参数下冷 block 入选概率低，LRU 污染效果弱；文档未说明推荐参数范围 |
| beam_search | ✅ 基本正确 | 时序压缩 gap 未记录；缺少在 `trace-scenarios.md` 中的文档 |

### 3. 修复执行

基于上述分析，队员要求执行以下修改：

- **删除 sliding_window**：移除生成函数、TraceMeta、GENERATORS 注册、所有 CLI 参数、文档章节、示例文件和相关引用
- **修复 multi_turn_dialogue**：新增 `response_tokens_std` 参数，用 `rng.gauss()` 产生回复长度抖动；删除死代码 `_CID_SYSTEM` 和 `_next_cids()`
- **修复 agent_tool_call**：默认 `num_sessions` 从 1 改为 3，使默认参数即可观测固定前缀被逐出
- **修复 zipf_stress 文档**：补充 LRU 污染可观察的参数范围表（α / blocks_per_request / GPU blocks 三档配置）
- **修复 beam_search 文档**：在 docstring 和 `trace-scenarios.md` 中记录时序压缩的已知局限
- **补齐 beam_search 文档**：该场景在 `trace-scenarios.md` 中完全缺失，新增完整章节（参数表、访问模式、压力机制、LRU 缺陷、使用示例）
- **文档清理**：更新所有文件中删除后残留的场景计数、编号、对比表；`trace-figures.md` 中删除滑动窗口场景图和 PPT 结论图中的对应柱状；`examples/traces/README.md` 新增 beam_search 行

### 4. 文档中的过时数据清理

`docs/progress/003-trace-scenarios-implementation.md` 和 `docs/ai-usage/2026-06-17-trace-scenarios.md` 中记录了 sliding_window 场景在集成测试中暴露 LRU 不足的测试数据（LRU 4.0% vs LFU 7.2%），该数据来自重构前的实现，当前代码已无法复现。队员要求标注这些内容为过时。

## AI辅助成果

### 新增文件

- `docs/ai-usage/2026-06-20-trace-cleanup.md` — 本文件
- `docs/progress/005-trace-cleanup.md` — 进度记录文件

### 修改文件

- `src/simulator/workload/traces.py`：
  - 删除 `generate_sliding_window()` 函数（~60 行）
  - 删除 `_CID_SYSTEM` 全局变量和 `_next_cids()` 函数
  - 删除 TRACE_METADATA 中的 `sliding_window` 条目（~50 行）
  - 从 GENERATORS 字典移除 `sliding_window`
  - 从模块 docstring 场景列表移除
  - multi_turn_dialogue：新增 `response_tokens_std=0.3` 参数，回复长度用 `rng.gauss()` 产生抖动
  - agent_tool_call：默认 `num_sessions` 从 1 改为 3
  - beam_search：docstring 新增时序压缩已知局限说明

- `src/simulator/cli.py`：
  - 删除 5 个 sliding-window CLI 参数（`--window-blocks`、`--window-stride`、`--recall-probability`、`--total-blocks-pool`、`--baseline-output`）
  - 从 `_collect_trace_params` 的 param_map 移除对应 5 个映射

- `docs/trace-scenarios.md`：
  - 删除整个「4. 滑动窗口 + 回溯」章节（~50 行）
  - 从场景对比表删除对应行
  - 删除「LRU 缺陷暴露指南」中的滑动窗口示例（~25 行）
  - 新增 beam_search 完整章节
  - 更新 agent_tool_call 默认 `num_sessions`、增加多 session 说明
  - multi_turn 参数表新增 `response_tokens_std`
  - zipf_stress 新增 LRU 污染参数建议表
  - 更新场景计数、章节编号、对比表行数

- `docs/trace-figures.md`：
  - 删除「4. 滑动窗口 + 回溯 — 场景图」章节（~40 行）
  - 更新 PPT 结论图（图 1/2 移除滑动窗口柱状）
  - 重新编号

- `README.md`：
  - 从场景清单移除 `sliding_window`
  - 删除 `--window-blocks` 和 `--recall-probability` 参数说明
  - 删除文件树中的 `sliding_window.jsonl`
  - 更新场景计数 6→5

- `examples/traces/README.md`：
  - 删除 `sliding_window.jsonl` 行
  - 新增 `beam_search.jsonl` 行
  - 更新计数

- `examples/traces/sliding_window.jsonl` — 已删除（16KB）

### 验证结果

- 5 种场景全部通过 CLI 端到端集成测试
- multi_turn_dialogue 输出长度方差验证：均值 ~250，范围 141-345（符合高斯 ±30%）
- agent_tool_call 默认 num_sessions=3 验证：36 条记录，`response_tokens_std=0.3` 场景 3 条记录
- 所有场景在 `--list-traces` 中正确显示
- 无 dangling 引用残留（grep 验证无 sliding_window 引用在 src/docs/examples 中）

## 人工复核要求

- `response_tokens_std=0.3` 的默认值可在实际使用中根据对话数据分布调整
- beam_search 的时序压缩 gap 是 trace 格式的固有限制，当前可接受
- zipf_stress 的 LRU 污染参数建议表中的数值来自理论计算，需在实际模拟中验证

## 第三方内容检查

本次实现全部为原创代码，仅使用 Python 标准库。无第三方内容引入。
