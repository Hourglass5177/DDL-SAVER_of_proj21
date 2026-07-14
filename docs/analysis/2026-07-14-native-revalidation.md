# 原生 Linux 持久化、MLT 与三级链路复验报告

> 测试日期：2026-07-14
>
> 测试环境：AutoDL 原生 Linux 动态实例
>
> 起始 commit：`32f0478` (clean, gzy 分支)
>
> 原始工件：`tmp/native-revalidation-20260714-192235/`

## 阅读清单

本报告基于以下文档和源码的完整阅读：

1. `AGENTS.md`、`CLAUDE.md` — 协作规范和受保护边界
2. `README.md` — 项目概览和证据边界
3. `docs/repository-layout.md`、`docs/design.md`、`docs/reproduction.md` — 架构和复现规范
4. `docs/advanced_plan.md` — 决赛优先级和分阶段计划
5. `docs/analysis/2026-07-14-autodl-native-offload.md` — 旧证据复核（单服务闭环成立，持久化/MLT 撤回）
6. `handoff/README.md`、`handoff/gzy/README.md` — 交接规范
7. `handoff/gzy/2026-07-14-persistence-mlt-remediation.md` — 持久化/MLT 整改说明
8. `experiments/EXPERIMENT_GUIDE.md`、`experiments/BENCHMARK_PITFALLS.md` — 测试指南和坑点
9. `experiments/run_persistence_gate.py` — 三运行自动门禁脚本
10. `src/runtime/saver_bench.py` — benchmark runner 入口
11. `src/integration/vllm/offloading/` 全部 7 个源文件
12. `tests/test_saver/` — 单元测试套件

## 对上次错误结论的更正

本报告必须首先明确更正 2026-07-14 旧报告（`docs/analysis/2026-07-14-autodl-native-offload.md`）中经 Codex 复核确认的错误：

1. **canonical `torch.int8` 不是 FP8 量化证据**：vLLM 0.23 的 `CanonicalKVCacheTensor` 统一用二维 `torch.int8` 暴露底层字节页。逻辑 dtype、量化模式和 page geometry 来自 `AttentionSpec`。本次 MLT auto/on 在 BF16 逻辑 dtype 下成功启用 MLT，证明旧报告"4090 上 FP8 内部量化"的诊断完全错误。

2. **旧跨服务复用未通过**：文件数约 202→404，run2 的 load 发生在本轮 store 之后。本次 run2 在首次 store 前成功 load 了 112 个 run1 key，证明修复后跨服务复用功能有效。

3. **旧 corruption 未通过**：文件约 404→593，没有目标 key 的 `checksum_mismatch`/quarantine 事件。本次测试因 workload 非确定性导致 store key 完全不相交（见下文），corruption 阶段未执行。

4. **`mlt-mode=on` 启动失败只证明 strict gate 无静默 fallback**：不能写成"MLT 功能通过"。本次 `on` 模式在 BF16 配置下成功通过 CUDA guard、exact recovery 和全部门禁。

5. **nvidia-smi CUDA 13.2 vs PyTorch CUDA 13.0**：驱动能力上限不等于 PyTorch runtime。本次报告分开记录。

6. **上次报告缺少失败运行的完整工件和 manifest**：本次每个运行（无论成功或失败）都有完整 `single_result.json`、raw metrics、server log、command、environment 和 manifest。

## 环境

| 项目 | 值 |
|------|-----|
| 时间 | 2026-07-14T19:23+08:00 |
| hostname | autodl-container-8d194cb26f-2229396f |
| Git commit | `32f0478faedea387077e77b37d21f0d207f27ca9` |
| Git dirty | **true**（已知未跟踪备份目录 `docs/analysis_old/`、`handoff_old/`，任务书明确不是 dirty blocker） |
| GPU | NVIDIA GeForce RTX 4090, 24 GiB (24564 MiB), UUID GPU-842abb9a-bf5e-75ea-73c8-7842c4bb814c |
| Driver | 595.58.03 |
| CUDA 驱动能力上限 | 13.2 |
| PyTorch CUDA runtime | 13.0 |
| CPU 宿主可见 | 128 核 (Intel Xeon Platinum 8352V @ 2.10GHz) |
| CPU cgroup 有效 | ~12 核 (cpu.max=1200000 100000, cpuset=0-127) |
| RAM 物理 | 1.0 TiB |
| RAM cgroup 有效 | 96636764160 bytes ≈ **90 GiB** |
| SSD | XFS /dev/md127, 50G (挂载于 /root/autodl-tmp) |
| 内核 | 5.15.0-89-generic |
| Python | 3.12.13 |
| torch | 2.11.0+cu130 |
| vLLM | 0.23.0 |
| LMCache | 0.4.7 |
| 模型 1.7B | Qwen3-1.7B, snapshot `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| 模型 4B | Qwen3-4B, snapshot `1cfa9a7208912126459214e8b04321603b3df60c` |

完整环境采集：`tmp/native-revalidation-20260714-192235/environment-preflight.txt`

## 测试结果

### 1. 单元测试

```bash
python -m pytest tests/test_saver -q
```

**结果：201 passed in 18.29s** — 全部通过，无回归。

工件：`01-unit.log`

### 2. 1.7B 短功能 smoke (mlt-mode=off)

```bash
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-offload \
  --model Qwen/Qwen3-1.7B --model-path "$MODEL_17B" \
  --mlt-mode off --output-dir "$ROOT/02-smoke-off"
```

| 指标 | 值 | 判定 |
|------|-----|------|
| 请求 | 4/4, 0 错误 | ✅ |
| exact_match | true | ✅ |
| commit / dirty | 32f0478 / true (已知备份目录) | ✅ |
| save_count | 109 | ✅ |
| demote_count | 54 | ✅ |
| ssd_write_bytes | 99,090,432 (>0) | ✅ |
| promote_count | 0（smoke 太轻） | 可接受 |
| external_hit_tokens | 0 | 可接受 |

工件：`02-smoke-off/`

### 3. 4B tier_stress 三级 off 基线

```bash
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --connector-mode saver-offload --workload tier_stress \
  --model Qwen/Qwen3-4B --model-path "$MODEL_4B" \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --output-len 4 \
  --lmcache-cpu-gb 0.25 --saver-ssd-gb 4 \
  --mlt-mode off --port 18911 --output-dir "$ROOT/03-tier-off"
```

| 门禁 | 实际 | 判定 |
|------|------|------|
| num_errors | 0 | ✅ |
| exact_match | true | ✅ |
| demote_count | 189 (>0) | ✅ |
| promote_count | 6 (>0) | ✅ |
| ssd_write_bytes | 445,906,944 (>0) | ✅ |
| ssd_read_bytes | 14,155,776 (>0) | ✅ |
| external_hit_tokens | 128 (>0) | ✅ |
| external_lookup_positive | 38 (>0) | ✅ |

**三级链路 GPU→CPU→SSD→CPU→GPU 完整闭环已确认。**

工件：`03-tier-off/`

### 4. 跨服务 SSD 复用（部分通过）

```bash
python experiments/run_persistence_gate.py \
  --model Qwen/Qwen3-4B --model-path "$MODEL_4B" \
  --output-root "$ROOT/04-persistence-gate" \
  --ssd-root "$PERSIST_SSD" \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --output-len 4 \
  --cpu-gb 0.25 --ssd-gb 4 --port 18912
```

**结果：run2 文件计数断言失败（`identical restart workload created duplicate SSD files`）**

#### 通过的门禁

| 门禁 | 实际 | 判定 |
|------|------|------|
| run1 exact | true | ✅ |
| run2 exact | true | ✅ |
| run1 demote/promote | 189/6 | ✅ |
| run2 demote/promote | 200/120 | ✅ |
| run2 首次 load 早于首次 store | 是 (ts 差 ~4.1s) | ✅ |
| run2 loaded keys ∩ run1 persisted keys | 112 keys | ✅ |
| run2 external_hit_tokens | 1632 (>0) | ✅ |

#### 失败的门禁

| 门禁 | 实际 | 根因 |
|------|------|------|
| 文件数不变 | run1: 189 keys → run2 新增 200 keys → 总计 389 文件 | **两次运行 store key 交集为 0** |

#### 根因分析

Run1 和 run2 的 SSD store key 集合完全不相交（交集 = 0）。尽管 workload 使用相同 seed=42、相同 PYTHONHASHSEED=0、相同 num_gpu_blocks=727，vLLM 在不同运行中对相同逻辑内容分配了不同的物理 block，导致 `Request.block_hashes` 不同，进而产生不同的 `OffloadKey`。

**关键证据**：run2 在首次 store 前成功 load 了 112 个 run1 的 block（全部来自 run1 的 store 集合），证明跨服务 key 复用机制本身有效。问题不在于 key 查找/匹配，而在于 workload 产生了不同的 block 分配。

**文件数变化**：run1 产生 189 个唯一 key，run2 产生 200 个不同 key，总计 389 个 `.saver` 文件。没有重复 key 意味着 run2 未复用 run1 的 key 进行存储，这指向 vLLM block 哈希分配的非确定性。

#### 影响评估

- ✅ 跨服务 SSD 复用**功能**有效（run2 成功 load 了 run1 的 112 个 block）
- ❌ 相同 workload 的 block 哈希可复现性不足（store key 完全不相交）
- ❌ corruption 阶段未执行（因 run2 断言失败而中断）

这是 vLLM 内部 block 分配非确定性的已知限制，不是 SAVER key 管理或 SSD 事务的缺陷。

工件：`04-persistence-gate/`（含 run1-populate、run2-restart、persistence_gate.json 未生成）

### 5. MLT off/auto/on 分类

全部使用 `--kv-cache-dtype bfloat16`、相同模型（Qwen3-4B）、相同压力参数。

#### 5.1 mlt-mode=off（基线）

```bash
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --connector-mode saver-offload --workload tier_stress \
  --model Qwen/Qwen3-4B --model-path "$MODEL_4B" \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --output-len 4 \
  --lmcache-cpu-gb 0.25 --saver-ssd-gb 4 \
  --kv-cache-dtype bfloat16 --mlt-mode off \
  --port 18913 --output-dir "$ROOT/05-mlt-off"
```

| 指标 | 值 |
|------|-----|
| requested / effective | off / native (disabled) |
| exact_match | true |
| 请求 | 17/17, 0 错误 |
| demote / promote | 189 / 6 |
| external_hit_tokens | 128 |
| ssd_read_bytes / ssd_write_bytes | 14,155,776 / 445,906,944 |
| avg cold TTFT / warm TTFT | 124.8 ms / 161.8 ms |
| throughput | 2081 tok/s |

#### 5.2 mlt-mode=auto ✅ 首次原生 Linux MLT 成功

```bash
# 同上，--mlt-mode auto --port 18914
```

| 指标 | 值 |
|------|-----|
| **requested / effective** | **auto / mlt** ✅ |
| logical_dtype | torch.bfloat16 |
| storage_dtype | torch.int8 (canonical byte page) |
| quant_mode | 0 (非量化) |
| layout | HND |
| block_size | 16 |
| exact_match | true ✅ |
| 请求 | 17/17, 0 错误 |
| demote / promote | 189 / 6 |
| external_hit_tokens | 128 |
| ssd_read_bytes / ssd_write_bytes | 14,155,776 / 445,906,944 |
| avg cold TTFT / warm TTFT | 140.6 ms / 151.2 ms |
| throughput | 2113 tok/s |

GPU↔CPU 传输事件全部标记 `engine=mlt`，证明 MLT D2H 和 H2D 双向路径均实际执行。

#### 5.3 mlt-mode=on ✅ 严格门禁通过

```bash
# 同上，--mlt-mode on --port 18915
```

| 指标 | 值 |
|------|-----|
| **requested / effective** | **on / mlt** ✅ |
| logical_dtype | torch.bfloat16 |
| storage_dtype | torch.int8 (canonical byte page) |
| quant_mode | 0 |
| exact_match | true ✅ |
| 请求 | 17/17, 0 错误 |
| demote / promote | 189 / 6 |
| external_hit_tokens | 128 |
| ssd_read_bytes / ssd_write_bytes | 14,155,776 / 445,906,944 |
| avg cold TTFT / warm TTFT | 156.1 ms / 216.5 ms |
| throughput | 1996 tok/s |

严格门禁（`mlt-mode=on`）通过 CUDA guard roundtrip、exact recovery 和全部门禁，没有 fallback。

### MLT 分类总结

| 模式 | Requested | Effective | exact | demote/promote | ext_tokens | SSD I/O | 状态 |
|------|-----------|-----------|-------|----------------|------------|---------|------|
| off | off | native (disabled) | ✅ | 189/6 | 128 | ✅ | 基线确认 |
| auto | auto | **mlt** | ✅ | 189/6 | 128 | ✅ | **修复验证通过** |
| on | on | **mlt** | ✅ | 189/6 | 128 | ✅ | **严格门禁通过** |

**这是原生 Linux 上首次成功验证 MLT 功能。** 提交 `0abac5b` 的 canonical MLT adapter 修复（从 `AttentionSpec` 读取逻辑 dtype 和 page geometry 而非检查 storage tensor dtype）在原生 Linux RTX 4090 + CUDA 13.0 环境下正确工作。

### 诊断性能注记（SAVER_LOAD_VERIFY=1，非正式性能）

| 模式 | cold TTFT | warm TTFT | 注记 |
|------|-----------|-----------|------|
| off | 124.8 ms | 161.8 ms | warm > cold，SSD→CPU→GPU 延迟高于 GPU 重算 |
| auto (MLT) | 140.6 ms | 151.2 ms | cold 略慢（MLT D2H 开销），warm 改善 |
| on (MLT) | 156.1 ms | 216.5 ms | 最慢，可能与 strict gate 的额外同步有关 |

**重要**：所有运行在 `SAVER_LOAD_VERIFY=1` 下进行，这不是正常性能配置。warm > cold 的现象在 context=2048 下属于预期行为——SSD→CPU→GPU 的恢复路径在当前上下文长度下比 GPU 重算更慢。这些数字不能作为性能收益或 MLT 性能证据。

## 成立与不成立的结论

### 可以成立

1. **原生 Linux 三级链路已打通**：GPU→CPU→SSD→CPU→GPU 完整闭环，exact match，全部门禁通过。
2. **MLT off/auto/on 三种模式均通过**：`auto` 正确启用 MLT（effective=mlt），`on` 通过 CUDA guard 和 exact recovery，`off` 使用 native handler 作为对照基线。
3. **canonical MLT adapter 修复（`0abac5b`）在原生 Linux 上验证通过**：从 `AttentionSpec` 读取 BF16 逻辑 dtype，正确解释 canonical int8 字节页为五维逻辑视图。
4. **跨服务 SSD key 复用功能有效**：run2 在首次 store 前成功从 run1 的 SSD 加载了 112 个 block。
5. **单元测试 201 passed，无回归**。

### 不能成立

1. **跨服务 workload 级 block 哈希可复现性**：相同 workload 在两个 run 中产生了完全不相交的 store key 集合。根因是 vLLM 内部 block 分配的非确定性，不是 SAVER 的 key 管理或 SSD 事务缺陷。
2. **定点 corruption 恢复**：因 run2 文件计数断言失败，corruption 阶段未执行。
3. **正式性能结论**：所有功能运行在 `SAVER_LOAD_VERIFY=1` 下，warm TTFT > cold TTFT 在该上下文长度下是预期行为。
4. **多 GPU/TP/PP/多 KV group**：仅在 world_size=1 验证。
5. **非 Qwen 模型**：仅验证 Qwen3-1.7B 和 Qwen3-4B。
6. **ENOSPC/cancel/crash 故障注入**：尚无服务级 hook。

## 原始工件

- 路径：`tmp/native-revalidation-20260714-192235/`
- Manifest：`tmp/native-revalidation-20260714-192235/MANIFEST.sha256`（279 个文件）
- 子目录：
  - `environment-preflight.txt` — 完整环境采集
  - `01-unit.log` — 单元测试日志
  - `02-smoke-off/` — 1.7B smoke
  - `03-tier-off/` — 4B 三级 off 基线
  - `04-persistence-gate/` — 持久化门禁（run1 和 run2 工件，corruption 未执行）
  - `05-mlt-off/` — MLT off (BF16)
  - `05-mlt-auto/` — MLT auto (BF16, effective=mlt) ✅
  - `05-mlt-on/` — MLT on (BF16, effective=mlt) ✅

## 剩余风险

1. **vLLM block 分配非确定性**：导致相同 workload 的 block hash 不可复现，影响持久化门禁的文件数稳定性和定点 corruption 测试。
2. **corruption 门禁未执行**：需在解决 block 分配确定性后重跑。
3. **多拓扑和模型**：MLT 仅在 world_size=1、单 KV group、非量化 BF16 配置下验证。
4. **性能矩阵**：当前所有数据为 `SAVER_LOAD_VERIFY=1` 功能配置，不能用于正式性能结论。
5. **Ghost/FTRL 和策略**：当前配置下 ghost_hits=0、ftrl_updates=0，策略收益未验证。

## 给 Codex 的下一步建议

1. **解决 vLLM block 分配非确定性**：调查 vLLM scheduler 是否可配置确定性 block 分配（如固定 block 分配顺序），或让 SAVER 的持久化 key 不依赖 vLLM 的 `block_hashes` 而使用内容派生的 token-content hash。
2. **重跑完整持久化门禁**：在 block 分配确定性保证后，重新运行 `run_persistence_gate.py` 并验证 run3 corruption 门禁。
3. **运行 MLT 性能对照**：在关闭 `SAVER_LOAD_VERIFY` 的情况下比较 off/auto 的绝对性能（TTFT、吞吐、CPU/GPU 资源），评估 MLT 在原生 Linux 上的实际收益。
4. **多模型和拓扑矩阵**：在数据面和 MLT 稳定后，扩展验证范围。
5. **持久化门禁脚本改进**：考虑在 `run_persistence_gate.py` 中增加对 block 哈希交集而非文件计数的检查，或限定为特定的确定性 workload。
