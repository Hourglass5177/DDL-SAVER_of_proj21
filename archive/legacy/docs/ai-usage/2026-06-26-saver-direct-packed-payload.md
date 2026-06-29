# AI使用记录：SAVER-v2 direct packed payload

日期：2026-06-26

## 使用方式

使用Codex接手项目后按启动检查读取文档、运行测试，并辅助实现SAVER-v2 direct packed payload保存。人工目标是解决`wait_for_save()`中pack阻塞，同时保持真实vLLM输出正确。

## 辅助内容

- 将`CpuTensorPayloadStore`改为保存layer时直接写入`KV_2LTD` packed buffer。
- 保持`save_block_layer/load_block_layers/has_complete_block`接口兼容。
- 修复packed解包给`BatchedCppCopyAdapter`时的非连续view问题。
- 为direct packed保存和替换补充回归测试。
- 尝试默认接入LMCache `multi_layer_kv_transfer`，发现真实smoke输出不匹配后改回显式opt-in。
- 更新进度、交接和复现文档。

## 验证结果

- 启动检查：`python -m pytest tests/test_saver -q`，初始结果`32 passed, 33 warnings`。
- 修改后定向测试：`15 passed, 33 warnings`。
- 修改后SAVER核心测试：`33 passed, 33 warnings`。
- 默认v2真实smoke：`python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18930`通过，12/12成功，exact match，`pt_files_added=0`。

## 失败记录

- `multi_layer_kv_transfer`默认打开后真实smoke请求成功但`exact_match=false`，不能作为默认路径。
- 加CUDA同步未修复输出不匹配。
- 加LMCache格式发现后一次smoke卡在服务启动阶段，已终止相关进程并确认GPU无残留。
