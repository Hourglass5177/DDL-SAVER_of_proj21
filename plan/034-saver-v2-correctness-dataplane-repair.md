# 034：SAVER-v2正确性与数据面修复计划

## 目标

先把SAVER-v2修回稳定、可复现、可解释的状态，再逐步打开高性能数据面实验路径。默认路径不得依赖未验证的packed buffer、C++ batch copy或LMCache `multi_layer_kv_transfer`。

## 调研依据

- vLLM `KVConnectorBase_V1`要求`scheduler`侧查询可多次调用且应避免副作用；`request_finished()`是在请求结束、block释放前的生命周期钩子。
- LMCache官方架构采用GPU/CPU/SSD多级KV存储，CPU DRAM作为热缓存，磁盘作为大容量后端，并强调异步写入、按需回取和pinned memory。
- LMCache layerwise transfer使用专门CUDA stream、临时GPU buffer和完整slot mapping；`multi_layer_kv_transfer`不能只靠一个packed tensor直接硬接。
- 其他队伍`project3136859-386816`把catalog residency、request bookkeeping和async mover拆开，`request_finished()`只清理请求态，不把逻辑KV对象直接标为不可加载。

## 修复范围

1. 生命周期：请求结束只解除pin和清理请求级字典；实际payload仍在CPU/SSD时，catalog必须保持可加载。
2. Catalog：class-level共享状态必须真正加锁，并提供测试清理接口。
3. Payload store：明确layered/packed布局；默认不自动pack；packed必须仍能被完整性检查和load路径识别。
4. SSD迁移：逻辑block用于catalog，实际`base|layer` key用于tier ledger和payload迁移。
5. GPU copy：默认路径保证正确性；实验adapter必须处理dtype/device和wait语义。
6. 策略测试：高代价强拒绝场景不能被随机exploration翻转。
7. 文档：交接文档必须说明DeepSeek后续20个提交中哪些是默认路径，哪些只是opt-in实验路径。

## 实施顺序

1. 修`SAVERCatalog`锁、全局清理和状态快照。
2. 修`SAVERConnector.request_finished()`和SSD movement key语义。
3. 修`CpuTensorPayloadStore`的packed布局元数据、完整性判断和load路径。
4. 修`GpuCopyAdapter`默认/实验路径的dtype、device、CUDA guard和wait。
5. 修`SAVERLoadingPolicy`探索边界，保证测试稳定。
6. 增加回归测试，覆盖catalog共享、request finish后复用、packed load、SSD layer迁移和copy adapter。
7. 跑聚焦测试、全量pytest和真实`saver-v2` smoke。

## 验收标准

- `python -m pytest tests/test_saver/test_memory_payload_store.py tests/test_saver/test_connector_payload.py tests/test_saver/test_runtime_control_plane.py tests/test_saver/test_gpu_copy.py -q`通过。
- `python -m pytest tests/test_policy_saver.py -q`通过。
- `python -m pytest -q`全绿。
- 真实smoke：`python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port <free-port>`通过，12/12成功，exact match，且`pt_files_added=0`。
- 未经单独CUDA形状测试前，不宣称LMCache `multi_layer_kv_transfer`已成为默认数据面。
