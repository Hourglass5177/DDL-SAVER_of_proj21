# 当前开发交接

最后更新：2026-06-25深夜（C++ CUDA扩展默认接入 + pack修复，warm 52ms exact_match）

## 项目状态总览

gzy分支，448测试通过。SAVERConnector v1已通过真实Qwen3-1.7B + vLLM 0.23.0端到端验证，48配置benchmark矩阵已完成。SAVER-v2已完成C++/CUDA数据面默认接入和正确性修复。

**最新smoke**: `python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18925`，12/12成功，exact match，`pt_files_added=0`，warm TTFT约52ms。

**默认数据面**: `BatchedCppCopyAdapter`——C++ `cudaMemcpyAsync` 在专用CUDA流上，224次CPU→GPU DMA。底层PinMemoryAllocator是cudaHostAlloc，直连DMA无需额外pin_memory。

**关键修复**：`request_finished()`不再标EVICTED；catalog class-level加锁；pack追加模式不破坏per-layer；SSD movement正确；GPU adapter补齐dtype/device/wait。

## GPU Copy Adapter体系

| Adapter | 语言 | 状态 | warm | 说明 |
|---------|------|------|------|------|
| BatchedCppCopyAdapter | C++/CUDA | ✅ 默认 | 52ms | cudaMemcpyAsync，224copy一次C++调用 |
| PinnedStreamCopyAdapter | Python/CUDA | ✅ 可选 | 56ms | copy_(non_blocking=True) on CUDA stream |
| CudaStreamCopyAdapter | Python/CUDA | ✅ 可选 | — | 双流+事件计时 |
| PerLayerCopyAdapter | Python | ✅ 可选 | 72ms | 同步copy_()，最稳定 |
| BatchedMemcpyAdapter | LMCache C | ❌ | SIGSEGV | LMCache 0.4.7 bug |

## 已完成

- ✅ SAVERConnector真实系统闭环（Qwen3-1.7B + vLLM 0.23.0）
- ✅ 请求门控（scheduler_patch 抑制APC）
- ✅ CpuTensorPayloadStore（零文件I/O）
- ✅ PinMemoryAllocator（cudaHostAlloc DMA）
- ✅ C++ batch_copy_cuda.cpp（JIT编译，默认接入）
- ✅ LMCache multi_layer_kv_transfer（代码就绪，GPUKVFormat正确）
- ✅ Packed payload（追加模式，不破坏per-layer）
- ✅ V2 50配置benchmark矩阵
- ✅ 448 passed测试
- ✅ P0/P1/P2全部缺陷修复

## 未完成/阻塞

| 问题 | 影响 | 状态 |
|------|------|------|
| pack在wait_for_save阻塞 | 无法启用packed payload | 默认关闭，需改为save时直接存contiguous |
| multi_layer_kv_transfer未接入 | 无法使用C++/CUDA批量传输 | 依赖packed payload |
| SSD长压测 | SSD load性能未知 | 代码就绪未验证 |
| 消融实验 | 无法证明组件贡献 | 未做 |
| 系统开销报告 | 比赛需要 | 未做 |

## 待办优先级

1. 解决pack阻塞——save时直接存contiguous格式
2. 接入multi_layer_kv_transfer默认load路径
3. 重跑v2完整矩阵验证性能
4. SSD真实长压测
5. 消融实验+系统开销报告
6. 比赛PPT和演示视频

## 常用命令

```bash
python -m pytest -q                          # 448 passed
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18924
```
