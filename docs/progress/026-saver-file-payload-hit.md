# 026：SAVER文件载荷正命中与worker KV回填

日期：2026-06-24

## 背景

上一阶段已经完成三级存储账本状态机和bytes payload迁移闭环，但`SAVERConnector`仍不能安全向vLLM声明正命中。核心问题是vLLM scheduler和worker跨进程通信只能传可序列化metadata，不能直接传KV tensor；如果scheduler提前返回正命中而worker没有真实回填KV cache，会造成错误推理。

## 完成内容

### 文件载荷仓库

新增`src/integration/vllm/payload_store.py`：

- 按content block key建立目录，按layer name保存单block tensor文件
- 用`layers.json`发布完整layer集合
- 用每个block的`manifest.json`记录已保存layer文件
- `has_complete_block()`只在全部已知layer存在时返回true
- `load_block_layer()`支持按目标KV cache的device/dtype恢复tensor

### vLLM Connector metadata协议

`src/integration/vllm/connector.py`新增：

- `SAVERRequestMeta`：单请求load/store计划
- `SAVERConnectorMetadata`：scheduler传给worker的可序列化metadata
- `build_connector_meta()`：把pending load和store计划封装到metadata
- `register_kv_caches()`：worker注册真实KV cache引用，并向文件仓库发布layer集合

### 安全正命中

`get_num_new_matched_tokens()`现在只在以下条件同时满足时返回正数：

- 请求能生成稳定content block key
- 文件载荷仓库知道完整layer集合
- prefix上的block连续存在完整manifest和全部layer文件
- 已命中token数大于`num_computed_tokens`

因此，未注册layer、缺任意layer、缺中间block时仍返回`(0, False)`或只返回连续prefix命中。

### worker侧KV回填

`start_load_kv()`在检测到`SAVERConnectorMetadata`后：

- 遍历load request的`block_ids/storage_keys`
- 对每个已注册layer读取对应block tensor
- 转换到目标KV cache的device/dtype
- 用`kv_cache[block_id].copy_(tensor)`回填vLLM paged KV槽位

`save_kv_layer()`改为保存真实block切片，而不是整层bytes：

- `kv_layer[block_id].detach().cpu().contiguous()`
- sealed full block保存，最后open tail跳过
- store cursor按`request_id|layer_name`隔离，避免第一层保存后阻断后续layer
- 同时写入SAVER CPU层bytes payload和文件tensor payload

## 测试

定向测试：

```bash
python -m pytest tests/test_saver/test_connector_payload.py -q
```

结果：3 passed，2 warnings。

模块测试：

```bash
python -m pytest tests/test_saver -q
```

结果：12 passed，2 warnings。

全量回归：

```bash
python -m pytest -q
```

结果：428 passed，75 warnings。

新增覆盖：

- Connector保存sealed block到CPU层
- 文件manifest完整时scheduler返回正命中token数
- 已计算token数会从命中token数中扣除
- worker按metadata从文件载荷回填注册KV cache
- open tail不回填、不保存

## 当前边界

这一步完成的是**机制闭环**，还不是比赛可展示的真实性能结果。仍需真实Qwen/vLLM smoke验证：

- vLLM完整引擎路径中`scheduled_new_reqs`字段是否和当前metadata生成完全一致
- 真实layer name是否和`register_kv_caches()`发布的一致
- 真实KV cache tensor第一维是否稳定对应block id
- 多层、多batch、多step时metadata生命周期是否符合预期
- 文件tensor回填是否带来正确prefix reuse和TTFT收益

下一步：跑SAVERConnector + Qwen的重复prefix smoke，再进入全链路benchmark和LMCache基线对比。
