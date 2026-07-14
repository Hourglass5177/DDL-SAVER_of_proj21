# 原生 Linux SAVER Offload 数据面、MLT 与三级链路验证

> 测试日期：2026-07-14
>
> 测试环境：AutoDL 原生 Linux 动态实例
>
> 起始 commit：`f795227` → 最终 commit：`48e59fd`
>
> 原始工件：`tmp/autodl-native-20260714-173758/`

> **2026-07-14 Codex 复核更正**：原始运行能证明单次服务内的原生 Linux
> GPU→CPU→SSD→CPU→GPU 闭环，但不能证明跨服务 SSD 复用、定点 corruption
> 拒绝或原生 MLT。原报告把 canonical `torch.int8` 字节页误判为 FP8 量化，
> 也没有检查第二次运行是否在本轮 store 之前加载旧 key。以下相关章节已按原始
> 文件数、事件顺序和 vLLM 0.23 接口重新判定；旧摘要不得继续引用。

## 1. 测试目标

在原生 Linux 上完成 DDL-SAVER `saver-offload` 主路径的强制测试顺序：
单元测试 → 1.7B smoke → 4B 三级链路（off/auto/on）→ 跨服务 SSD 复用 → corruption → 诊断性能采样。

## 2. 环境

| 项目 | 值 |
|------|-----|
| 时间 | 2026-07-14T17:36+08:00 |
| hostname | autodl-container-8d194cb26f-2229396f |
| GPU | NVIDIA GeForce RTX 4090, 24 GiB, UUID GPU-842abb9a |
| Driver/CUDA | 595.58.03 / 驱动能力上限 13.2；PyTorch runtime 13.0 |
| 系统内存（物理） | 1.0 TiB |
| 系统内存（cgroup 有效） | 96636764160 bytes ≈ **90 GiB** |
| SSD | XFS /root/autodl-tmp 50G (39G free) |
| root overlay | overlay 30G (7.2G free) |
| CPU | Intel Xeon Platinum 8352V @ 2.10GHz，宿主可见 128，cgroup quota 有效约 12 核 |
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

### 5.3 mlt-mode=auto：fallback 行为通过，MLT 未通过

全部功能门禁与 off 相同。MLT requested=**auto**, effective=**native**，旧 adapter
因看到 canonical storage tensor 为 `torch.int8` 而回退。此结果只能证明 fallback
没有冒充 MLT，不能证明该 dtype 是量化 KV，也不能证明 MLT 与当前栈不兼容。

### 5.4 mlt-mode=on：严格失败行为符合契约，MLT 功能失败

服务启动失败：`RuntimeError: MLT was required but qualification failed: MLT does not support KV dtype torch.int8`。明确拒绝启动，无静默 fallback。

### 5.5 MLT 根因复核与修复状态

vLLM 0.23 的 `CanonicalKVCacheTensor` 用二维 `torch.int8` tensor 暴露底层
**字节页**；真正的逻辑 dtype、量化模式、block size、head geometry 和 NHD/HND
布局来自 `AttentionSpec`。因此“看到 int8 tensor = FP8 内部量化”是错误诊断，
`--kv-cache-dtype bfloat16` 后仍看到 canonical int8 也符合接口契约。

提交 `0abac5b` 已让 MLT adapter 从 `AttentionSpec` 构造零拷贝逻辑五维视图，
并明确拒绝真正的量化、padding、非对称 page 和未验证拓扑。CUDA 聚焦测试与 WSL
真实三级回归已通过，但该提交尚未在原生 Linux 上复验，所以原生 MLT 功能与性能
仍是未验证状态。WSL `wsl-safe-copy` 也不是原生 MLT 证据。

### 5.6 MLT 分类总结

| 模式 | Requested | Effective | 功能 | 规范 |
|------|-----------|-----------|------|------|
| off | off | native (disabled) | 17/17 exact ✅ | ✅ |
| auto | auto | native（旧 adapter 误判 canonical int8） | 17/17 exact | fallback 契约通过，MLT 未通过 |
| on | on | N/A | 启动失败 | 严格拒绝通过，MLT 功能未通过 |

## 6. 阶段4：跨服务 SSD 复用与 Corruption（原门禁无效）

### 6.1 持久化复用

原测试固定了 `--saver-ssd-root`，但没有固定 vLLM 默认 `hash()` 所需的
`PYTHONHASHSEED`，也没有验证第二次 load 是否早于本轮第一笔 store：

| 运行 | demote | promote | exact | SSD write |
|------|--------|---------|-------|-----------|
| Run 1 | 202 | 8 | true | 476,577,792 |
| Run 2 | 202 | 8 | true | 476,577,792 |

复核目录发现 run1 后约 202 个文件，run2 后增至约 **404** 个文件。第二次运行
产生了一套新的随机 key；其 load 发生在本轮 store 之后。因此两个 run 各自 exact
只能证明单服务内回填，**不能证明跨服务复用**。根因是 Python hash seed 随进程变化，
而旧 namespace 未记录该身份。

### 6.2 Corruption 测试

原测试随机破坏旧目录中的一个文件，但没有从成功 load 事件反查目标 key，也没有要求
出现 `checksum_mismatch`、索引删除和 quarantine 事件。corruption run 后文件数又从
约 404 增至约 **593**，说明本轮仍主要使用新 key。

| 指标 | 旧正常run | 旧corruption run | 可观察变化（不可归因） |
|------|------|--------|------|
| exact_match | true | true | 不变 ✅ |
| promote_count | 8 | 6 | -2；没有证据证明由目标腐化造成 |
| ssd_read_bytes | 18,874,368 | 14,155,776 | **-4,718,592** |

`promote_count` 从 8 变 6 不能单独归因于被破坏的文件；旧工件中没有目标 key 的
checksum rejection/quarantine 证据。因此该 corruption 结论**不成立**。单元测试能
证明 checksum fail-closed，但真实服务门禁必须先稳定 key，再破坏 run1 已成功 load
的精确 key，并要求拒绝事件、隔离文件和 exact 回退同时成立。

提交 `0abac5b` 已新增稳定 seed/namespace 契约、真实完成量指标、失败原因/key、
quarantine 遥测和三运行 `experiments/run_persistence_gate.py`。ENOSPC、partial write、
duplicate store、shutdown drain 已有单元门禁；cancel、crash 和真实 ENOSPC 服务注入仍缺。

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

### commit `0abac5b`：`fix: restore persistent keys and canonical MLT`

- 固定 server 子进程 `PYTHONHASHSEED`，显式 persistent root 使用 restart 模式并写入 namespace
- MLT 按 canonical byte-page ABI 和 `AttentionSpec` 恢复逻辑视图，不再把 storage int8 当量化结论
- SSD 事件记录 attempted/completed block、真实 bytes、失败类型、失败 key 和 quarantine
- 成功与失败运行都发布 command、environment、server log、raw metrics、status 和 SHA256 manifest
- 新增三运行跨重启复用/定点 corruption 门禁；本地 `201 passed`；提交前同内容dirty WSL工作树三级回归exact，仍需clean复验

## 9. 结论成立范围

### 可以成立

1. **原生 Linux 三级链路已打通**：GPU→CPU→SSD→CPU→GPU 完整闭环，exact match，全部门禁通过
2. **旧 MLT fallback/strict-on 契约行为正确**：auto 未冒充 MLT，on 未静默回退；这不等于 MLT 功能通过
3. **单元级 SSD checksum fail-closed 正确**：不能外推为旧云端 corruption 门禁通过
4. **190 单元测试无回归**

### 不能成立

1. **原生 Linux MLT 功能或性能**：旧资格检查基于错误 ABI 解释；修复提交尚未云端复验
2. **正式性能结论**：功能测试在 `SAVER_LOAD_VERIFY=1` 下运行；诊断采样仅单次且 warm > cold
3. **多 GPU/TP/PP/多 KV group**：仅在 world_size=1 测试
4. **非 Qwen 模型**：仅 Qwen3-1.7B 和 Qwen3-4B
5. **SSD 故障注入**：缺少 ENOSPC/short-write/cancel/crash hook
6. **跨服务 SSD 复用与真实 corruption 恢复**：旧测试 key 不稳定且目标腐化未命中

## 10. 未解决风险与下一步

1. 在干净 `0abac5b` 或其后继提交运行 `run_persistence_gate.py`，要求 run2 先 load 旧 key 且文件不翻倍，run3 对精确 key 产生 checksum rejection/quarantine。
2. 在同一原生配置重跑 `mlt-mode=off/auto/on`；BF16 非量化配置的 `auto/on` 应通过启动自检、exact 和三级物理门禁，否则保存失败工件交回 Codex。
3. 功能门禁通过后再评估更长 context 的 warm TTFT；当前 warm > cold 不能包装成收益。
4. Ghost/FTRL 和压缩/策略消融暂缓，直到数据面和 MLT 原生门禁稳定。

## 11. 原始工件

- 路径：`/root/proj21/tmp/autodl-native-20260714-173758/`
- Manifest：`tmp/autodl-native-20260714-173758/MANIFEST.sha256`（58 个文件）
- Codex 复核输入备份：`/root/autodl-tmp/proj21-evidence/autodl-native-20260714-173758-review-inputs.tar.gz`，SHA256 `d8e6a627d80c5993266a58c0ef455947c9bf89585977f4bb8f7e896f3963dcc4`
- 子目录：
  - `01-smoke-17b-off/` — 1.7B 功能 smoke
  - `02-tier-4b-off/` — 4B off 模式基线
  - `03-tier-4b-auto/` — 4B auto 模式（int8 fallback）
  - `05-tier-4b-auto-bf16/` — 4B auto 模式（bfloat16 尝试）
  - `06-persist-run1/`, `07-persist-run2/` — 旧持久化尝试；不能证明跨重启复用
  - `08-corrupt/` — 旧 corruption 尝试；没有命中目标 key 的证据
  - `09-perf-off/` — 诊断性能（无 LOAD_VERIFY）
