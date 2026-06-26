# 设计方案

## 目标

DDL-SAVER面向AI推理负载优化KVCache存储管理。系统在GPU显存、CPU内存和SSD外存之间保存、迁移和回填KVblock，目标是在有限显存下提升长上下文和共享prefix场景的可复用能力。

当前比赛主线是自有三级存储系统+vLLMConnector集成，不再把LMCache策略插件作为主线。

## 当前架构

```text
vLLM0.23.0
  Scheduler / Worker / PagedAttention
        |
        | KVConnectorBase_V1
        v
src/integration/vllm/
  SAVERConnector / SAVERConnectorV2
  block_planner.py
  memory/file payload协议
  scheduler_patch.py
        |
        v
src/saver/
  storage/      GPU/CPU/SSD tier和BlockLedger
  runtime/      catalog、movement、admission、policy facade
  dataplane/    CPU payload store、GPU copy adapter、LMCache-derived边界
  engine/       协调器和驱逐引擎
  scoring/      特征、ghost tracker、FTRL
        |
        v
GPU / CPU pinned memory / SSD
```

## 关键路径

### 保存

1. vLLM worker调用`save_kv_layer()`。
2. Connector只保存sealed full block，跳过open tail。
3. `CpuTensorPayloadStore`在allocator可用且KV形状匹配时直接写入`KV_2LTD`packed CPUbuffer。
4. runtime catalog记录每个logical block的layer完整性和tier状态。

### 命中

1. scheduler侧根据请求token生成稳定content key。
2. 只有prefix连续block全部layer完整时，`get_num_new_matched_tokens()`才返回正命中。
3. metadata只传可序列化信息，不传Tensor。

### 加载

1. worker侧`start_load_kv()`读取metadata。
2. 默认路径从packed CPUbuffer解包连续CPUtensor。
3. `BatchedCppCopyAdapter`通过C++`cudaMemcpyAsync`批量回填vLLM paged KVcache。
4. `multi_layer_kv_transfer`仍是显式实验路径，不默认启用。

## 当前代码边界

| 路径 | 状态 |
| --- | --- |
| `src/saver/` | 当前自有三级存储主线 |
| `src/integration/vllm/` | 当前vLLM集成主线 |
| `src/runtime/saver_bench.py` | 当前真实smoke/benchmark入口 |
| `tests/test_saver/` | 当前有效测试 |
| `archive/legacy/` | 旧模拟器、旧LMCache策略插件、旧测试和旧文档 |

## 第三方边界

- vLLM：Apache-2.0，通过`KVConnectorBase_V1`集成，不修改vLLM源码。
- LMCache：Apache-2.0，仅在`src/saver/dataplane/lmcache_derived/`中保留最小衍生适配边界。
- 旧LMCache策略插件已归档，不作为当前主线收益来源。

## 已验证

```bash
python -m pytest -q
# 33 passed, 33 warnings

python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18930
# 12/12 success, exact_match=true, pt_files_added=0
```

## 风险

- `multi_layer_kv_transfer`默认打开会导致真实smoke输出不匹配，必须先做独立CUDAround-trip测试。
- SSD真实load和长压测还未完成。
- 当前小矩阵和消融实验还需重跑，不能把smoke结果写成完整性能收益。
