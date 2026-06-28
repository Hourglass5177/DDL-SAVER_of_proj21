# 进度记录索引

## 最新进展（2026-06-28）

### v2 崩溃彻底修复（8 bugs）
- BUG 1: `_load_packed_blocks_unpack` Phase 2 死代码引用未导入函数 → NameError
- BUG 2: `_free_if_allocator_backed` / `_free_any` 把clone堆地址注入PinMemoryAllocator → 内存损坏
- BUG 3: Fallback路径销毁已有packed buffer → 数据丢失
- BUG 4: 压缩路径缺少free调用 → 内存泄漏
- BUG 5: `try_pack_contiguous` 重复计数 → 账本错误
- BUG 6: `_save_direct_packed_layer` 缺少门控 → 一致性修复
- BUG 7: `_load_request_blocks` 无异常保护 → 防御
- BUG 8: MLT CUDA kernel hang (CUDA 13.0+r580) → 绕过改用BatchedCppCopyAdapter

### 模型策略调整
- 主力模型: Qwen3-4B (8GB)，通过gpu_util=0.35-0.50调节驱逐压力
- 8B模型在24GB GPU OOM → 已删除省16GB空间
- context长度扩展到4096 (gpu≥0.40) 和8192 (gpu=0.50)

### v2 smoke验证
- 22/22 success, exact_match=true
- 三级迁移: eviction=1, demote=8
- 无.pt文件，无crash，无hang

## 验证
```bash
python -m pytest -q  # 85 passed
```
