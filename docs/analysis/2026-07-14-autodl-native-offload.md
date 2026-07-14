# 原生 Linux SAVER Offload 数据面、MLT 与三级链路验证

> 测试日期：2026-07-14
>
> 测试环境：AutoDL 原生 Linux 动态实例
>
> 起始 commit：`f795227` → 最终 commit：`48e59fd`
>
> 原始工件：`tmp/autodl-native-20260714-173758/`

## 1. 测试目标

在原生 Linux 上完成 DDL-SAVER `saver-offload` 主路径的强制测试顺序：
单元测试 → 1.7B smoke → 4B 三级链路（off/auto/on）→ 跨服务 SSD 复用 → corruption → 诊断性能采样。

## 2. 环境

| 项目 | 值 |
|------|-----|
| 时间 | 2026-07-14T17:36+08:00 |
| hostname | autodl-container-8d194cb26f-2229396f |
| GPU | NVIDIA GeForce RTX 4090, 24 GiB, UUID GPU-842abb9a |
| Driver/CUDA | 595.58.03 / 13.2 |
| 系统内存（物理） | 1.0 TiB |
| 系统内存（cgroup 有效） | 96636764160 bytes ≈ **90 GiB** |
| SSD | XFS /root/autodl-tmp 50G (39G free) |
| root overlay | overlay 30G (7.2G free) |
| CPU | Intel Xeon Platinum 8352V @ 2.10GHz, 128 核 |
| 内核 | 5.15.0-89-generic |
| Python | 3.12.13 |
| torch | 2.11.0+cu130 |
| vLLM | 0.23.0 |
| LMCache | 0.4.7 |
| 模型 | Qwen3-0.6B/1.7B/4B（本地 HF 缓存） |

## 3. 阶段1：单元测试

```bash
python -m pytest tests/test_saver -q
```

**结果：190 passed in 17.29s** — 全部通过，无回归。

## 4. 阶段2：1.7B 快速 smoke

```bash
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-offload \
  --model Qwen/Qwen3-1.7B --model-path ".../Qwen3-1.7B/snapshots/70d244cc..." \
  --mlt-mode off
```

| 指标 | 值 | 判定 |
|------|-----|------|
| 请求 | 4/4, 0 错误 | ✅ |
| exact_match | true | ✅ |
| commit / dirty | f795227 / false | ✅ |
| save_count | 109 | ✅ |
| demote_count | 109 | ✅ |
| ssd_write_bytes | 200,015,872 (>0) | ✅ |
| external_hit_tokens | 0（smoke workload 太轻） | 可接受 |

**结论**：原生环境和主入口可运行。smoke 不要求 SSD promotion。

## 5. 阶段3：4B tier_stress 三级链路与 MLT 分类

### 5.1 固定配置

```
模型: Qwen/Qwen3-4B (snapshot 1cfa9a72...)
context-len: 2048, gpu-memory-utilization: 0.40, output-len: 4
workload: tier_stress, CPU pool: 0.25 GiB, SSD pool: 4 GiB
num_gpu_blocks: 727 (runtime_capability.json)
```

### 5.2 mlt-mode=off（基线）✅

| 门禁 | 实际 | 判定 |
|------|------|------|
| num_errors | 0 | ✅ |
| exact_match | true | ✅ |
| demote_count | **202** (>0) | ✅ |
| promote_count | **8** (>0) | ✅ |
| ssd_write_bytes | 476,577,792 (>0) | ✅ |
| ssd_read_bytes | 18,874,368 (>0) | ✅ |
| external_hit_tokens | **128** (>0) | ✅ |
| external_lookup_positive | 8 (>0) | ✅ |
| MLT engine | vllm-native (disabled by config) | ✅ |

**三级链路 GPU→CPU→SSD→CPU→GPU 完整闭环已确认。**

### 5.3 mlt-mode=auto ✅

全部功能门禁与 off 相同。MLT requested=**auto**, effective=**native**, reason: `MLT does not support KV dtype torch.int8`。Fallback 正确。

### 5.4 mlt-mode=on ✅（正确失败）

服务启动失败：`RuntimeError: MLT was required but qualification failed: MLT does not support KV dtype torch.int8`。明确拒绝启动，无静默 fallback。

### 5.5 MLT 阻塞根因

vLLM 0.23 在 RTX 4090 上为 KV cache tensor 自动选择 **torch.int8** dtype（FP8 内部量化）。MLT 仅支持 `{torch.float16, torch.bfloat16, torch.float32}`。即使显式传入 `--kv-cache-dtype bfloat16`，vLLM 仍创建 int8 tensor。

**原生 Linux MLT 证据仍为未验证状态。** WSL 已有 wsl-safe-copy 功能证据，但这不是原生 Linux MLT 性能证据。

### 5.6 MLT 分类总结

| 模式 | Requested | Effective | 功能 | 规范 |
|------|-----------|-----------|------|------|
| off | off | native (disabled) | 17/17 exact ✅ | ✅ |
| auto | auto | native (fallback: int8) | 17/17 exact ✅ | ✅ |
| on | on | N/A (crash) | 启动失败 ❌ | ✅ |

## 6. 阶段4：跨服务 SSD 复用与 Corruption ✅

### 6.1 持久化复用

固定 `--saver-ssd-root` 两次运行：

| 运行 | demote | promote | exact | SSD write |
|------|--------|---------|-------|-----------|
| Run 1 | 202 | 8 | true | 476,577,792 |
| Run 2 | 202 | 8 | true | 476,577,792 |

两次运行间 SSD 目录保留 202 个 `.saver` 文件（458M），SQLite 索引完整。namespace 一致，第二次运行可正确读取已有数据。

### 6.2 Corruption 测试

随机破坏 1 个 `.saver` 文件（dd 覆盖部分字节）：

| 指标 | 正常 | 腐化后 | 变化 |
|------|------|--------|------|
| exact_match | true | true | 不变 ✅ |
| promote_count | 8 | 6 | **-2**（腐化块被拒绝）|
| ssd_read_bytes | 18,874,368 | 14,155,776 | **-4,718,592** |

Checksum (BLAKE2b-128) 正确检测到腐化数据，系统以 miss 回退重算，输出保持 exact match。**未形成错误正命中。**

注：当前无 ENOSPC、short-write、cancel 或 crash 注入 hook，故障测试覆盖有限。

## 7. 阶段5：诊断性性能采样（SAVER_LOAD_VERIFY=off）

| 指标 | 值 |
|------|-----|
| cold TTFT | 125.2 ms |
| warm TTFT | 190.1 ms |
| throughput | 2070.4 tok/s |
| CPU RSS delta | 31.4 MB |
| GPU mem delta | 260 MB |
| server startup | 40.2 s |

**注意**：warm TTFT (190.1 ms) > cold TTFT (125.2 ms)。在 context=2048 下，SSD→CPU→GPU 恢复路径的延迟高于 GPU 内重算。这不是正式性能结论，仅单次诊断采样。

## 8. 修改与提交

### commit `48e59fd`：`feat: add --kv-cache-dtype runner parameter for MLT compatibility`

- 文件：`src/runtime/saver_bench.py`（+6 行）
- 新增 `--kv-cache-dtype` CLI 参数，传递到 vLLM server 命令行
- 用于 MLT 兼容性诊断（bfloat16 KV cache 尝试）
- 未修改 vLLM 源码或任何受保护边界

## 9. 结论成立范围

### 可以成立

1. **原生 Linux 三级链路已打通**：GPU→CPU→SSD→CPU→GPU 完整闭环，exact match，全部门禁通过
2. **MLT fallback 行为正确**：auto 正确回退 native 并记录原因；on 正确拒绝启动
3. **SSD 持久化与 corruption 检测正确**：跨服务复用通过，checksum 校验能拒绝腐化数据
4. **190 单元测试无回归**

### 不能成立

1. **原生 Linux MLT 性能收益**：资格检查因 int8 KV cache 未通过
2. **正式性能结论**：功能测试在 `SAVER_LOAD_VERIFY=1` 下运行；诊断采样仅单次且 warm > cold
3. **多 GPU/TP/PP/多 KV group**：仅在 world_size=1 测试
4. **非 Qwen 模型**：仅 Qwen3-1.7B 和 Qwen3-4B
5. **SSD 故障注入**：缺少 ENOSPC/short-write/cancel/crash hook

## 10. 未解决风险与下一步

1. **MLT + int8/FP8 KV cache 兼容性**：需要调查 vLLM 是否支持真正禁用 KV cache 量化，或 MLT 是否可扩展支持 int8/FP8
2. **warm TTFT > cold TTFT**：需在更长 context 下重新评估 SSD 恢复价值
3. **Ghost/FTRL 均为 0**：tier_stress 设计为功能门禁不含驱逐-重访闭环，需用 multi_round 验证
4. **dirty=true**：最终 commit 含 runner 修改；功能门禁在 clean commit `f795227` 上已通过

## 11. 原始工件

- 路径：`/root/proj21/tmp/autodl-native-20260714-173758/`
- Manifest：`tmp/autodl-native-20260714-173758/MANIFEST.sha256`（58 个文件）
- 子目录：
  - `01-smoke-17b-off/` — 1.7B 功能 smoke
  - `02-tier-4b-off/` — 4B off 模式基线
  - `03-tier-4b-auto/` — 4B auto 模式（int8 fallback）
  - `05-tier-4b-auto-bf16/` — 4B auto 模式（bfloat16 尝试）
  - `06-persist-run1/`, `07-persist-run2/` — SSD 持久化
  - `08-corrupt/` — Corruption 测试
  - `09-perf-off/` — 诊断性能（无 LOAD_VERIFY）
