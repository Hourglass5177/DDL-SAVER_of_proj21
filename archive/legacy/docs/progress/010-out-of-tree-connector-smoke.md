# 010：Out-of-Tree动态Connector加载Smoke Test

- 日期：2026-06-20
- 阶段：阶段2 — Connector接口与trace对齐（Step 6）

## 完成内容

### 最小out-of-tree Connector

新增 `src/runtime/proj21_connector.py` — `Proj21Connector` 类，继承 `KVConnectorBase_V1`，实现全部 6 个 abstract 方法：

- **Scheduler侧**：`get_num_new_matched_tokens`（返回0，冷miss）、`update_state_after_alloc`（no-op）、`build_connector_meta`（返回空metadata）
- **Worker侧**：`start_load_kv` / `wait_for_layer_load` / `save_kv_layer` / `wait_for_save`（全部no-op）

当前为透明pass-through模式，不实现任何驱逐、加载或压缩策略。后续里程碑中将逐步加入策略逻辑。

### 动态加载机制

使用 vLLM 的 `kv_connector_module_path` + `kv_connector` 配置，无需修改 vLLM 源码：

```python
kv_transfer_config = {
    "kv_connector": "Proj21Connector",
    "kv_connector_module_path": "src.runtime.proj21_connector",
    "kv_role": "kv_both",
}
```

vLLM 的 `KVConnectorFactory` 通过 `importlib.import_module(module_path)` 动态加载，然后用 `getattr(module, class_name)` 获取类。

### Smoke测试脚本

- `src/runtime/proj21_connector_smoke.py` — 离线模式（`LLM()`）测试
- `scripts/run_proj21_connector_smoke.sh` — Shell入口

## 验证结果

WSL2 + Qwen3-0.6B + vLLM 0.23.0：

- vLLM 日志显示两次 connector 初始化（scheduler + worker）：`Creating v1 connector with name: Proj21Connector`
- 推理正常完成，生成 8 tokens：`' Paris. The capital of Italy is Rome'`
- 零错误退出

## 关键证据

```
INFO ... [factory.py:62] Creating v1 connector with name: Proj21Connector ...
WARNING ... [base.py:190] Initializing KVConnectorBase_V1. This API is experimental ...
[OK] vLLM started without errors
Output: ' Paris. The capital of Italy is Rome'
Smoke test PASSED — out-of-tree Connector loaded successfully
```
