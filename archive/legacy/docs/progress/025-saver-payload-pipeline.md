# 025：SAVER三级存储bytes payload闭环

日期：2026-06-24

## 背景

竞品调研后确认，proj21的核心交付应是GPU/CPU/SSD三级异构存储系统，而不是只在LMCache上替换驱逐策略。此前`src/saver/`已有账本和策略骨架，但真实payload路径仍为空，`SAVERConnector`也只能pass-through。

## 完成内容

### 存储状态机与容量守恒

- `BlockLedger`新增`RESIDENT`、`IN_TRANSIT_UP`、`IN_TRANSIT_DOWN`、`EVICTED`状态
- 新增`sealed`、`writable_tail`、`generation`、`pending_transfer_id`、`source_tier`、`target_tier`
- `StorageTier`新增`reserved_bytes`，迁移前先reserve目标容量
- `TieredStorageManager.migrate_block()`改为两阶段同步迁移：reserve目标 → 分配目标 → 写payload → 释放源 → 更新账本
- 失败时释放reservation/目标分配并恢复原ledger，避免丢源数据

### bytes payload读写

- `CpuTier`支持`write_data/read_data`
- `GpuTier`在未绑定vLLM BlockPool时支持fake/test payload
- `SsdTier`复用段日志读写payload
- `TieredStorageManager.write_payload/read_payload`统一封装当前层读写
- `register_block(..., preferred_tier=Tier.CPU)`用于Connector外部payload，避免申请vLLM GPU block

### vLLM block planner

新增`src/integration/vllm/block_planner.py`：

- `BlockGeometry`、`BlockKey`、`StoreCursor`
- token/block hash生成稳定content key
- block id到BlockKey的位置映射
- `pending_store_plan()`只保存sealed full block，跳过最后一个open tail
- `pending_load_plan()`按external token span生成加载计划

### SAVERConnector最小安全接入

- `get_num_new_matched_tokens()`记录content keys，但仍返回`(0, False)`，禁止未真实加载前虚报命中
- `update_state_after_alloc()`记录request到block id/key映射
- `save_kv_layer()`把sealed block的序列化KV layer bytes保存到CPU层
- `start_load_kv()`生成可加载计划并计数，暂不回填vLLM KV tensor

### SSD闸门

新增`src/runtime/saver_ssd_gate.py`，测量：

- `ssd_random_read_us_per_block`
- `ssd_chunk_read_us`
- `ssd_seq_read_bandwidth`
- `ratio = ssd_chunk_read_us / single_token_decode_us`
- `decision = performance_path | cold_layer_only | backing_store_only`

### 其他稳定性修复

- `SAVERLoadingPolicy`在`load_cost_us <= 0`或`recompute_cost_us <= 0`时确定性返回load，不再被EG探索随机翻转

## 测试

```bash
python -m pytest tests/test_saver tests/test_policy_saver.py tests/test_runtime_policy.py -q
```

结果：164 passed，44 warnings（vLLM/OpenTelemetry导入警告）。

全量回归：

```bash
python -m pytest -q
```

结果：426 passed，75 warnings（vLLM/OpenTelemetry导入警告）。

新增覆盖：

- GPU↔CPU payload round-trip
- CPU↔SSD payload round-trip
- 迁移失败rollback
- open tail不可迁移，sealed后可迁移
- reserved容量迁移后释放
- Connector只保存sealed block，且payload落CPU层
- block planner跳过open tail并正确计算external span

## 025阶段边界（已被026阶段推进）

025阶段完成的是**bytes payload闭环**，当时还不是完整vLLM正命中加载。彼时`start_load_kv()`还没有把payload恢复到vLLM期望的KV tensor/block布局，因此该阶段的`get_num_new_matched_tokens()`保持返回0。

026阶段已经实现worker侧KV tensor恢复和文件manifest守门的正命中。最新边界见`docs/progress/026-saver-file-payload-hit.md`和`docs/handoff/current.md`。

## 后续推进

本文件记录025阶段的历史边界。026阶段已经新增文件tensor payload store、manifest完整性正命中安全门和worker侧KV cache回填，见`docs/progress/026-saver-file-payload-hit.md`。截至026阶段，机制闭环已通过单元测试，但仍未完成真实Qwen/vLLM端到端smoke和benchmark收益验证。
