# AI使用记录：SAVER-native v2控制面

日期：2026-06-25

## 使用场景

使用Codex辅助完成SAVER-native v2第一阶段工程重构：

- 根据现有项目文档、比赛要求、LMCache/HotMigrate调研结论制定改造计划；
- 新增SAVER v2控制面模块；
- 修复异步保存计数器回写缺陷；
- 增加v2 connector入口和benchmark选项；
- 编写并运行回归测试；
- 更新交接、README、进度文档。

## 人工决策

- 坚持自有三级存储系统主线，不把项目退化成LMCache插件。
- v2第一阶段先实现稳定控制面和入口，暂不一次性替换全部数据面。
- LMCache相关复用必须放入显式`lmcache_derived`边界，后续按Apache-2.0要求披露来源。
- 保留v1作为已验证真实系统基线，v2作为可并行benchmark的新入口。

## 产出

- `src/saver/runtime/`
- `src/saver/dataplane/lmcache_derived/`
- `src/integration/vllm/connector_v2.py`
- `tests/test_saver/test_runtime_control_plane.py`
- `docs/progress/028-saver-native-v2-control-plane.md`

## 验证

```text
python -m pytest tests/test_saver -q -> 18 passed
python -m pytest -q -> 434 passed
```

后续同日继续使用Codex推进`saver-v2`入口验证：

- 修复`src/runtime/saver_bench.py`直接执行时的`sys.path`问题；
- 增加`saver-v2` connector mode；
- 运行真实Qwen3-1.7B smoke，12/12请求成功，输出exact match。

继续推进v2数据面第一步：

- 新增`CpuTensorPayloadStore`，让v2在单进程路径中绕过逐block/layer `.pt`文件；
- 真实Qwen3-1.7B smoke保持12/12成功，输出exact match；
- `.pt`文件新增从224降到0。

随后审查并修复030阶段缺陷：

- 修复跨实例complete cache陈旧问题；
- 为内存payload store增加容量账本和LRU驱逐；
- 将内部payload包装为LMCache `TensorMemoryObj`，作为后续allocator/GPU connector接入边界；
- 真实Qwen3-1.7B smoke继续保持12/12成功，输出exact match，`.pt`新增为0。

继续推进v2 load路径：

- 增加`load_block_layers()`块级批量接口；
- 让`SAVERConnectorV2`按block-major方式加载同一block的多层payload；
- 补充v2 connector单元测试；
- 真实Qwen3-1.7B smoke保持12/12成功，输出exact match，`.pt`新增为0。
