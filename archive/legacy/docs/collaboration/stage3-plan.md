# 阶段3：策略试验台与双主线筛选 — 任务与分工

日期：2026-06-20

## 总体路线

先接LMCache、再分策略。高致远先完成LMCache内部决策点接入，让Proj21Connector能真正控制LMCache行为。然后驱逐策略（高致远）和加载策略（李金轩）并行推进，沈茜琳负责压缩/稀疏化调研和实验对比材料。

## 分工总览

| 成员 | 阶段3职责 |
|------|---------|
| **高致远** | LMCache接口接入、Proj21Connector升级、驱逐策略实现、真实系统对照实验 |
| **李金轩** | LoadingPolicy接口设计、加载策略实现、消融实验设计 |
| **沈茜琳** | 对照实验trace参数设计、指标对比表格和图表、KV Cache压缩/稀疏化算法调研 |

## 任务详情

### 一、LMCache决策点接入（高致远）

**目标**：让Proj21Connector从pass-through升级为真正控制LMCache行为的Connector。

LMCache有三层可介入的决策点：

| 层级 | 决策内容 | 介入方式 |
|------|---------|---------|
| 连接器层 | 是否lookup、是否store、加载多少token | 在Proj21Connector中覆写scheduler方法 |
| 引擎层 | store/retrieve的chunk筛选 | 通过mask控制 |
| 存储层 | CPU内存驱逐策略 | `config.cache_policy`（LRU/LFU/FIFO/MRU） |

**具体步骤**：

1. Proj21Connector包装LMCacheConnectorV1，在关键决策点插入本队逻辑：
   - `get_num_new_matched_tokens()`：先调LMCache查找，再根据策略决定返回多少命中token
   - `build_connector_meta()`：在SaveSpec中标记skip_save条件
   - Worker侧全部委托给LMCache（复用数据搬运能力）
2. 通过`kv_connector_extra_config`传递策略参数（min_retrieve_tokens、skip_save_decode、cache_policy等）
3. 验证不同配置下LMCache行为差异可观测
4. 输出策略接口文档给队友

**产出**：
- 升级后的`src/runtime/proj21_connector.py`
- 多个策略配置文件（`configs/proj21_*.yaml`）
- 策略接口说明文档

### 二、驱逐策略实现（高致远）

**目标**：在模拟器中实现并对比多种驱逐策略，选出最优候选接入真实系统。

在模拟器中实现以下策略（使用Stage 2新增的`ref_count`、`parent_chunk_hash`等元数据）：

| 策略 | 核心思路 | 使用的元数据 |
|------|---------|-------------|
| SharedAwareEviction | 优先驱逐ref_count=0的块，保护共享块 | `ref_count` |
| CompletionAwareEviction | 优先驱逐已完成请求的块 | `active_requests` |
| PrefixChainEviction | 按链式前缀关系成组驱逐 | `parent_chunk_hash` |
| HybridEviction | 综合共享度+频率+新近度的打分驱逐 | `ref_count` + `access_count` + `last_access_step` |

5种trace场景下对比LRU/LFU/FIFO基线，选出最优候选。

**产出**：
- `src/simulator/policy/eviction.py` 新增策略类
- 驱逐策略对照实验结果

### 三、加载策略设计（李金轩）

**目标**：设计LoadingPolicy接口，实现加载策略并在模拟器中验证。

新增LoadingPolicy抽象接口（决定是加载还是重算、加载多少），实现：

| 策略 | 核心思路 |
|------|---------|
| FixedChunkLoading | 固定chunk大小加载（基线） |
| AdaptiveChunkLoading | 根据带宽和命中长度自适应调整chunk |
| LoadOrRecompute | 当加载成本>重算成本时选择重算 |

在模拟器中与驱逐策略组合验证。

**产出**：
- `src/simulator/policy/base.py` 新增LoadingPolicy接口
- 加载策略实现
- 消融实验设计

### 四、压缩/稀疏化调研（沈茜琳）

**目标**：为阶段5的压缩/稀疏化模块做前期调研和方向判断。

- 调研KV Cache compression、quantization、token dropping相关方案
- 在模拟器中用压缩率参数做方向判断（block缩小、传输减少、命中保持）
- 调研vLLM Quantized KV Cache和LMCache compression已有能力

**产出**：
- KV Cache压缩/稀疏化调研笔记
- 模拟压缩率实验结果

### 五、实验对比材料（沈茜琳）

**目标**：为阶段3对照实验准备trace参数和对比材料。

- 为驱逐和加载策略对照设计trace参数矩阵（GPU压力维度、共享比例维度、到达率维度）
- 整理75组实验的指标对比表格模板
- 准备阶段总结用的对比图表

**产出**：
- trace参数矩阵
- 实验对比表格和图表

## 对照实验矩阵

模拟器实验覆盖：

- 5种trace场景（multi_turn_dialogue、rag_long_doc、agent_tool_call、zipf_stress、beam_search）
- 5种驱逐策略（LRU基线、LFU、SharedAware、CompletionAware、Hybrid）
- 3种加载策略（FixedChunk基线、AdaptiveChunk、LoadOrRecompute）

真实系统验证：

- 模拟器选出的最优候选接入Proj21Connector
- 使用vllm serve benchmark测量TTFT/ITL/吞吐/内存
- 与LMCache默认策略对比

消融实验：

- baseline（LMCache默认）
- 仅驱逐（加载保持默认）
- 仅加载（驱逐保持默认）
- 驱逐+加载（组合）

## 时间线

| 阶段 | 内容 | 负责人 |
|------|------|--------|
| Phase 1 | LMCache决策点接入 | 高致远 |
| Phase 2（并行） | 驱逐策略实现 / 加载策略设计 / 压缩调研 | 高致远 / 李金轩 / 沈茜琳 |
| Phase 3 | 对照实验与消融 | 三人共同 |

## 注意事项

- 不修改PagedAttention或CUDA attention kernel
- 不从零实现LMCache替代品（复用其数据搬运后端）
- 策略只依赖真实系统可获得的元数据，不使用"上帝视角"
- 阶段5才正式推进压缩/稀疏化的真实系统接入
