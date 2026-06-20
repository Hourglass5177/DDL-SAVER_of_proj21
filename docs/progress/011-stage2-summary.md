# 阶段2总结：Connector接口与trace对齐

- 日期：2026-06-20
- 阶段：阶段2 完成

## 阶段目标

让工作负载（trace）、真实事件（vLLM KV Cache Events）、模拟器和未来自研Connector使用**同一套语义**。不要求它们完全等同，但要求它们之间的映射关系是明确、可验证的。

这个目标听起来抽象，实际要解决的问题很具体：在此之前，模拟器用的是自己定义的`prefill/decode/finish`事件，真实vLLM+LMCache产生的是`BlockStored`/`BlockRemoved`事件，而trace生成器产出的是一组不带事件类型的JSON记录。三套东西互不兼容，无法互相验证。阶段2的目标就是把它们统一。

## 完成情况

阶段2的6个步骤全部完成：

| 步骤 | 产出 | 核心价值 |
|------|------|---------|
| 1. 梳理KVConnectorBase_V1接口 | `docs/kv-connector-interface-reference.md` | 团队共用的接口契约文档 |
| 2. 定义统一KV事件schema | `src/events/` + `docs/kv-event-schema.md` | 8种事件类型，兼容vLLM |
| 3. trace兼容层 | 修改`traces.py`/`trace.py`/CLI | 新旧格式互通 |
| 4. 工作负载覆盖 | 5种trace场景（chat/RAG/agent/Zipf/beam_search） | 覆盖主要推理场景 |
| 5. 模拟器升级 | KVBlock+7字段、engine事件发射 | 能与真实trace对比 |
| 6. 动态Connector smoke | `Proj21Connector` out-of-tree加载验证通过 | 证明不修改vLLM源码就能接入 |

## 完成过程与思路

### Step 1：先把vLLM的接口搞清楚

vLLM的KVConnectorBase_V1是一个约30个方法的抽象类，分为scheduler侧和worker侧。如果一开始就想全部理解，很容易陷入细节。我们的做法是：先按调用时序梳理方法的"必须实现"和"可选覆盖"，再对照LMCache的实际实现理解每个方法在真实系统中做了什么。

关键产出是一份结构化的参考文档，标注了每个方法是abstract还是optional、在什么时机被调用、LMCache怎么实现的、对本队有什么启示。这份文档后续Steps 2-6都在用。

### Step 2：定义"我们能理解、vLLM也能理解"的事件格式

vLLM有三种KV事件：BlockStored（11个字段）、BlockRemoved（3个字段）、AllBlocksCleared（无字段）。LMCache只产生BlockStored的一个子集（缺少group_idx、extra_keys等）。

我们的做法是：以vLLM的事件为基础，保持字段完整兼容，再扩展Connector决策事件（ConnectorLookup/Load/Store）和请求生命周期事件（RequestEnqueued/Finished）。总共8种事件类型，通过`type`字段区分。这样同一份JSONL文件既能表示合成trace，也能导入真实采集的事件。

### Step 3：让现有代码平滑迁移

现有的trace生成器产出的是一组dict（LMCache lookup-hash格式）。如果直接改掉所有接口，测试会大面积失败。我们的做法是：

- `_make_record` 改为返回 `RequestEnqueued` 对象（而非dict）
- `records_to_requests` 和 `compute_trace_stats` 同时接受新旧两种类型
- `read_trace_file` 自动检测旧格式（无`type`字段→视为RequestEnqueued）
- `RequestEnqueued.to_legacy_record()` 提供显式的向后转换

这样既完成了迁移，又没有破坏任何现有功能。全部16个测试保持通过。

### Step 4：确认工作负载已覆盖

沈茜琳在阶段1完成的5种trace场景（multi_turn_dialogue→chat、rag_long_doc→RAG、agent_tool_call→agent、zipf_stress→压力测试、beam_search→生成场景）直接对应Module A要求的chat/RAG/agent三类工作负载。KV Cache Events采集也在Milestone 1的smoke test中完成。因此Step 4的实质工作在阶段2开始前就已就绪。

### Step 5：让模拟器"说"vLLM能理解的话

这是阶段2中最重的一步。模拟器之前只是一个"自己玩自己"的系统——分配block、驱逐block、记录命中率，但不产生任何标准事件。升级的核心思路是：**模拟器的每一步操作，都用一个标准事件来记录**。

具体做了以下改动：

1. **KVBlock新增7个字段**：parent_chunk_hash（链式前缀关系）、medium（存储介质）、group_idx（缓存组）、ref_count（跨请求共享引用计数）、extra_keys、kv_cache_spec_kind、kv_cache_spec_sliding_window。这些字段直接对应vLLM BlockStored的字段。

2. **Engine增加事件发射机制**：`_place_block`后发射BlockStored（记录block被放到哪个tier），`_evict_from_gpu`后发射BlockRemoved（记录block从哪个tier被驱逐）。`_promote_block`既发射BlockRemoved也发射BlockStored（因为block换了层级）。一个RAG场景的端到端测试产生了10个事件（8个BlockStored + 2个BlockRemoved）。

3. **引用计数**：当多个请求共享同一个prefix block时（prefix cache hit），该block的ref_count递增。这为后续的驱逐策略提供了关键元数据——共享度高的block不应该被轻易驱逐。

4. **chunk粒度独立建模**：新增`--chunk-size`参数（默认等于block_size=16）。vLLM的page是16 tokens，LMCache的chunk是256 tokens，现在模拟器可以区分这两个粒度。

### Step 6：证明"不改vLLM源码也能接入"

这是对比赛评分标准的直接响应——评分标准要求"尽量不修改推理框架源码"。我们创建了一个最小化的`Proj21Connector`，继承`KVConnectorBase_V1`，实现全部6个abstract方法（全部为no-op pass-through）。它的作用不是做任何实际优化，而是证明加载路径是通的。

vLLM加载外部Connector的机制是：在`KVTransferConfig`中设置`kv_connector_module_path`（Python模块路径）+ `kv_connector`（类名），`KVConnectorFactory`会通过`importlib.import_module`动态加载。整个过程不需要修改vLLM一行源码。

实际运行结果：vLLM日志显示`Creating v1 connector with name: Proj21Connector`，connector被初始化两次（scheduler + worker），推理正常完成，输出8个token。到此，接口层面的"能不能接入"问题已经回答完了。

## 阶段2的核心价值

阶段2没有产出任何新的KV Cache策略。它的价值在于建立了"理解vLLM→定义标准→对齐现有系统→验证接入路径"的完整闭环。这个闭环让后续的策略开发有了明确的目标和可验证的手段：

- **模拟器中验证**：新策略在模拟器中跑分，产生标准事件
- **真实系统中验证**：同一个策略通过动态Connector接入vLLM，产生同样格式的事件
- **对比分析**：两份事件可以通过同一个分析脚本比较，验证模拟器预测是否准确

## 下一阶段

阶段3：策略试验台与双主线筛选。在已对齐的模拟器中完成LRU/LFU/FIFO/Random基线对照，并从加载/传输和驱逐/放置两个方向各筛选一个候选策略进入真实系统。
