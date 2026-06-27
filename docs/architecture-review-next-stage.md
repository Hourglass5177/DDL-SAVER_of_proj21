# 三级存储系统架构审查与下一阶段路线

日期：2026-06-26

## 结论

当前仓库已经从早期模拟器和LMCache策略插件路线，收敛到“自有GPU/CPU/SSD三级KVCache存储系统+vLLMConnector集成”。系统已经具备真实Qwen+vLLM端到端正确性验证：`saver-v2`smoke为12/12成功、exactmatch、`pt_files_added=0`。

下一阶段不应继续扩散新路线，而应围绕三个硬目标推进：

1. 把当前CPU主路径的正确性和性能矩阵做扎实。
2. 把SSD从“可迁移单测路径”推进到“真实长压测可解释路径”。
3. 把`multi_layer_kv_transfer`从实验开关推进到有独立CUDAround-trip证明的候选默认路径。

## 当前架构

```text
vLLM0.23.0
  Scheduler / Worker / PagedAttention
        |
        | KVConnectorBase_V1
        v
src/integration/vllm/
  SAVERConnector
  SAVERConnectorV2
  scheduler_patch.py
  block_planner.py
        |
        v
src/saver/
  runtime/      catalog + movement + policy facade
  storage/      GpuTier + CpuTier + SsdTier + TieredStorageManager
  dataplane/    CpuTensorPayloadStore + GPU copy adapter
  engine/       coordinator + eviction/ghost/FTRL
  scoring/      features + learner + ghost tracker
        |
        v
GPU paged KVcache / CPU pinned memory / SSD segment log
```

## 主链路

### 1. 保存链路

1. scheduler侧`build_connector_meta()`生成请求级metadata，只包含可序列化的block id和content storage key。
2. worker侧`save_kv_layer()`只保存sealed full block，跳过open tail。
3. `AsyncSaver`接收每个layer/block的GPUtensor，保存到payloadstore和storage ledger。
4. `SAVERConnectorV2`默认使用`CpuTensorPayloadStore`，在`save_kv_layer()`阶段直接写入`KV_2LTD`packed CPUbuffer。
5. 保存成功后`record_layer_saved()`更新v2catalog的layer完整性和tier状态。

关键收益：正命中不再只依赖目录，而是要求真实payload存在且layer完整；directpacked避免了`wait_for_save()`阶段per-layer到packed的二次阻塞。

### 2. 命中链路

1. scheduler侧按token prefix生成稳定content key。
2. `SAVERCatalog.count_complete_prefix()`只统计连续、完整、loadable的block。
3. `get_num_new_matched_tokens()`返回block对齐的external tokens，并保留至少一个block给本地计算，避免空batch。
4. scheduler patch用于抑制vLLMAPC干扰，避免把APC cachedtokens误当作SAVER命中。

关键收益：命中口径比早期路线更严格，能够避免“目录命中但无法回填”的伪命中。

### 3. 加载链路

1. worker侧`start_load_kv()`读取metadata并调用`_load_request_blocks()`。
2. 默认路径从`CpuTensorPayloadStore.load_block_layers()`取CPUtensor。
3. packed payload在load时按layer解包为连续CPUtensor。
4. `BatchedCppCopyAdapter`把多个CPU到GPU拷贝合并到C++扩展调用，通过`cudaMemcpyAsync`回填vLLM paged KVcache。
5. `multi_layer_kv_transfer`保留为`enable_multi_layer_transfer`显式实验路径，当前不能默认启用。

关键收益：默认路径已绕过`torch.save`文件热路径，且把Python层copy循环降到C++层。

### 4. 迁移链路

1. `TieredStorageManager`维护每个block/layer key的`BlockLedger`。
2. `CpuTier`和`SsdTier`提供容量、分配、释放、读写payload能力。
3. 当CPU使用率超过阈值，`_maybe_demote_to_ssd()`为完整block的所有layer key提交CPU到SSD迁移任务。
4. `MovementScheduler`出队后由`_drain_movement_queue()`同步调用`migrate_block()`。
5. catalog状态通过`complete_transition()`更新为`SSD_READY`等状态。

关键收益：控制面已具备GPU/CPU/SSD三级状态机和迁移账本；当前短板是真实长压测不足，SSD仍主要是单测验证。

## 优点

### 工程边界清楚

- 不修改vLLM源码，只通过`KVConnectorBase_V1`接入。
- 自有代码和LMCache衍生边界分离，LMCache相关适配集中在`src/saver/dataplane/lmcache_derived/`。
- 旧模拟器、旧LMCache策略插件和旧测试已归档，当前主线更容易解释。

### 正确性口径比早期稳

- metadata不携带Tensor。
- 没有真实payload和完整layer时不返回正命中。
- request finish只释放pin和bookkeeping，不把可复用KV错误标成evicted。
- 当前默认测试集覆盖connector payload、runtime control plane、storage迁移、GPUcopy和memory store。

### 数据面已有可讲的系统优化

- directpacked CPU保存减少后处理阻塞。
- pin memory allocator用于DMA友好的CPUbuffer。
- 默认`BatchedCppCopyAdapter`把大量小copy收敛到C++扩展。
- `multi_layer_kv_transfer`作为下一步优化点已具备代码边界。

### 策略面已有可扩展基础

- catalog、movement、policy engine、ghost tracker、FTRL learner已经拆开。
- 命中反馈和ghost反馈进入策略更新路径。
- 后续消融可以分别关闭gate、FTRL、SSD和copy adapter。

## 缺点与风险

### SSD还不是强证据路径

当前SSD路径有账本、segment log和单测，但缺少长时间真实vLLM压力测试。现在不能把“支持SSD迁移”写成“SSD在真实推理中带来收益”，只能写成“SSD层代码路径和单元验证已具备”。

### packed和multi-layer load仍有格式风险

directpacked保存已经完成，但`multi_layer_kv_transfer`默认打开会导致真实smoke输出不匹配。这里很可能存在layout、layer顺序、block维度或LMCache格式语义不一致，必须先用最小CUDAround-trip测试定位。

### 控制面和数据面仍有双账本问题

系统同时存在：

- `SAVERCatalog`的logical object状态；
- `TieredStorageManager`的layer key ledger；
- `CpuTensorPayloadStore`的class-level payload state。

这能解决vLLM多connector实例共享问题，但也容易出现catalog认为ready、payloadstore已LRU淘汰、storage ledger仍存在的状态不一致。下一阶段需要增加一致性审计和metrics。

### 异步保存仍可能隐藏延迟

`save_kv_layer()`提交到`AsyncSaver`后才record layer ready。当前smoke能过，但benchmark需要区分：

- forward同步GPU到CPU开销；
- AsyncSaver后台排队时间；
- payloadstore写入时间；
- catalog ready时间。

否则难以解释TTFT/ITL变化。

### benchmark证据还不完整

当前最强证据是smoke exactmatch，不是完整收益矩阵。需要重跑：

- 默认v2小矩阵；
- vLLMAPC和LMCacheCPU基线；
- gate/FTRL/SSD/copy adapter消融；
- 系统开销统计。

## 与LMCache对比

LMCache是成熟KVCache层，公开说明支持把KVCache移出GPU到CPU、本地存储和远端后端，并支持跨请求、会话和engine实例复用；也提供丰富observability和多种存储/传输后端。vLLM和LMCache也支持通过动态connector方式集成，不需要改vLLM源码。

对比结论：

| 维度 | SAVER当前系统 | LMCache |
| --- | --- | --- |
| 定位 | 比赛项目，自有三级存储和策略实验平台 | 成熟通用KVCache系统 |
| 集成 | vLLM`KVConnectorBase_V1`，自有connector | vLLM官方/动态connector生态更成熟 |
| 存储层 | GPU/CPU/SSD，SSD真实长压测待补 | CPU、local disk、Redis/Valkey、Mooncake、InfiniStore、S3、NIXL、GDS等更多后端 |
| 数据面 | directpacked CPUbuffer + C++cudaMemcpyAsync adapter | 内建KVtransfer和多后端传输能力更完整 |
| 策略 | SAVER自有catalog/movement/policy/FTRL，可做比赛创新点 | 更偏生产级通用缓存和后端抽象 |
| 观测 | 当前较弱，主要靠测试和benchmark字段 | 公开强调request/token级命中、生命周期和性能metrics |
| 风险 | 正确性路径刚稳定，矩阵和SSD证据不足 | 系统复杂，比赛中直接复用难体现本队增量 |

本队应避免和LMCache拼“通用生产能力”。更合理的比赛叙事是：借鉴其Connector和部分数据搬运思想，但核心贡献放在自有三级状态机、可解释策略、directpacked数据面、vLLM真实回填验证和消融实验。

## 与公开同类路线对比

目前没有可核验的其他参赛队实现细节，不能编造具体队伍方案。可公开对比的是同类系统路线：

- vLLM原生GPU缓存：简单稳定，但容量受GPU显存限制。
- LMCache：成熟tiered KVCache系统，后端丰富，生产观测强。
- Dynamo/KVBM类系统：公开文档强调LLMruntime、logical block management、transport三层结构，支持CPU/disk cache tier并结合KV-aware routing和分离式服务。
- FlexKV/远端KV系统类路线：通常强调远端共享、传输后端或分离式prefill/decode。

SAVER当前差异点：

- 更适合比赛单机/WSL/实验室环境落地，路径短，可完全解释。
- 不追求分布式共享，优先把单机GPU/CPU/SSD三层打通。
- 策略层更突出SAVER算法、ghost反馈、FTRL和成本感知load/store。
- 短板是生态和观测能力弱，缺少多节点、远端后端和生产级metrics。

## 下一阶段P0/P1/P2任务

### P0：守住正确性

1. 保持`python -m pytest -q`稳定通过。
2. 保持`saver-v2`smoke 12/12 exactmatch、`pt_files_added=0`。
3. 增加catalog/payloadstore/storage ledger一致性检查。
4. 禁止把`multi_layer_kv_transfer`设为默认，直到独立测试和真实smoke都通过。

### P1：补齐multi-layer CUDAround-trip

1. 构造fake paged KVcache，覆盖至少2层、2个block。
2. 用`save_gpu_to_contiguous()`保存到`KV_2LTD`buffer。
3. 清空目标KVcache。
4. 用`load_contiguous_to_gpu()`回填。
5. 对比逐元素一致性，记录layout、layer order、block id映射。
6. 通过后再跑真实Qwen smoke。

### P1：SSD真实链路验证

1. 扩展`saver_ssd_gate.py`，覆盖连续store、CPU到SSDdemote、SSD到CPU/GPUload。
2. 增加真实vLLM小压测，触发CPU容量压力。
3. 记录SSD读写延迟、迁移字节数、catalog状态变化和失败重试。
4. 给SSD路径增加至少一个端到端用例或可复现脚本。

### P1：性能矩阵与消融

1. 默认v2小矩阵：directpacked + BatchedCppCopyAdapter。
2. baseline：vLLMAPC、LMCacheCPU、无外部KV。
3. 消融：gate off、FTRL off、SSD off、copy adapter替换。
4. 指标：TTFT、ITL、吞吐、命中tokens、loaded payload count、CPU RSS、GPU显存、SSD bytes。

### P2：观测和报告

1. 为runtime stats输出稳定JSON。
2. 增加catalog/payload/storage一致性审计命令。
3. 用`saver_analyse.py`生成对比表和图。
4. 准备PPT中的架构图、链路图、实验表和第三方边界说明。

## 建议保留的比赛叙事

一句话：SAVER不是复刻LMCache，而是在vLLMConnector接口上实现一个可解释、可消融、面向AI推理负载的单机三级KVCache存储管理系统。

可强调的贡献：

1. 自有GPU/CPU/SSD三级对象状态机和迁移账本。
2. 真实vLLMConnector闭环，正命中必须真实回填。
3. directpacked CPU保存和C++CUDA批量回填数据面。
4. SAVER策略引擎：成本感知admission/load、ghost反馈、FTRL在线更新。
5. 系统化消融：把APC、LMCache和自有路径严格分开。
