# 008 V2 Dataplane and Packed Payload

## 覆盖原始记录

- `030-saver-v2-memory-payload-store.md`
- `031-saver-v2-memory-store-audit.md`
- `032-saver-v2-batched-load-interface.md`
- `034-saver-v2-correctness-dataplane-repair.md`
- `035-saver-direct-packed-payload.md`

## 阶段成果

v2数据面完成了CPU内存payloadstore、pinmemoryallocator、5种GPUcopyadapter和C++CUDA扩展默认接入。默认加载路径使用`BatchedCppCopyAdapter`，通过JIT编译的`batch_copy_cuda.cpp`执行`cudaMemcpyAsync`批量拷贝。

memorypayloadstore审计和correctness修复补齐了层完整性、block覆盖、load返回值、allocator清理、格式常量和跨实例共享状态等问题。当前测试覆盖了packed和per-layerfallback并存、缺层不误报命中、CPU/SSD迁移后仍保持逻辑目录一致等关键行为。

directpacked保存已把pack从`wait_for_save`后处理改为`save_kv_layer`阶段直接保存contiguous`KV_2LTD`格式，避免per-layer到pack的二次阻塞拷贝。`multi_layer_kv_transfer`代码仍保留为显式实验路径，默认未启用，等待独立CUDAround-trip测试确认。

## 阶段结束时状态

- 当前默认数据面：directpacked保存 + `BatchedCppCopyAdapter`加载。
- `multi_layer_kv_transfer`通过`enable_multi_layer_transfer`显式开启。
- 当时的测试集为`python -m pytest -q`，记录到33 passed和33 warnings。当前测试状态以`handoff/`和主线测试命令为准。
