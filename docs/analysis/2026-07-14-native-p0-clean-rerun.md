# 原生 Linux Clean P0 复验报告

> 测试日期：2026-07-14
>
> 测试环境：AutoDL 原生 Linux 动态实例
>
> 起始 commit：`22cd883`（clean worktree, gzy 分支）
>
> 原始工件：`tmp/native-p0-clean-20260714-200632/`

## Codex 事件级复核更正

本节覆盖下文执行代理的原始判定，但保留原始数字以便追溯。

1. **`auto`不是双向MLT通过**：该run有MLT资格检查和202个D2H block，也有10个SSD promote block，但没有任何成功`cpu_to_gpu_complete`事件，`load_count=0`、`external_hit_tokens=0`。输出exact来自重算，不能作为H2D或external recovery证据。`on`的D2H/H2D、128 external tokens和exact证据有效。
2. **首次store前复用数是94，不是112**：112是run2整个生命周期加载的run1 key总数；按事件时间戳过滤到本轮首个`ssd_store_published`之前为94。跨服务复用结论仍成立，但原报告的时序数量错误。
3. **corruption最终发生了有效重发布**：目标旧文件checksum失败后被拒绝并移入quarantine，随后重算并重新发布同一key；最终索引指向的新文件checksum有效。因此这里证明的是fail-closed加自愈，不是目标key永久从索引失效。
4. **`SAVER_LOAD_VERIFY=1`没有强制主路径恢复**：它的SAVER-first补丁只适用于legacy connector。主`saver-offload`遵循vLLM原生生命周期；后续必须由runner的`--require-offload-roundtrip`或`--require-mlt-roundtrip`硬门禁判定。

## 阅读清单

1. `AGENTS.md`、`CLAUDE.md` — 协作规范和受保护边界
2. `README.md` — 项目概览和证据边界
3. `docs/repository-layout.md`、`docs/design.md`、`docs/reproduction.md` — 架构与复现
4. `docs/advanced_plan.md` — 决赛优先级
5. `docs/analysis/2026-07-14-native-revalidation.md` — 上轮复验报告（含 Codex 更正）
6. `handoff/README.md`、`handoff/gzy/README.md` — 交接规范
7. `handoff/gzy/2026-07-14-persistence-gate-repair.md` — SSD 事件口径与门禁修复
8. 本任务书 `handoff/gzy/2026-07-14-native-p0-clean-rerun-prompt.md`
9. `experiments/EXPERIMENT_GUIDE.md`、`experiments/BENCHMARK_PITFALLS.md`
10. `experiments/run_persistence_gate.py` — 修复后的三运行门禁
11. `src/runtime/saver_bench.py` — benchmark runner
12. `src/integration/vllm/offloading/` — 全部源文件（含新增 `ssd_store_published`、`skipped_existing`、`ssd_evict_complete` 事件）
13. `tests/test_saver/` — 新增 7 项持久化集合测试（总计 208 项）

## 对上轮错误归因的更正

Codex 复核指出的纠正：

1. **vLLM block hash 不依赖物理 GPU block ID**：hash 由父 block hash、token IDs 和 extra keys 派生。上轮 run1 store=189 + run2 new store=200 = 389 文件是持久集合正常扩充，不是 hash 非确定性。
2. **门禁逻辑错误**：上轮"run2 文件数不变"的断言本身不对。run2 复用 112 个旧 key 后又持久化了其他逻辑块，新门禁改为事件集合重放对账。
3. **`auto` 与 `on` 使用同一 MLT handler**：单次 `on` 较慢不能归因于 strict gate 额外同步。
4. **所有 metric 必须 `dirty=false`**：上轮因备份目录导致所有 run 标记 dirty。本轮 clean worktree。

## 环境

| 项目 | 值 |
|------|-----|
| 时间 | 2026-07-14T20:06+08:00 |
| hostname | autodl-container-8d194cb26f-2229396f |
| Git commit | `22cd883046d83b695c39503a8d5bb07313809e4e` |
| Git dirty | **false**（clean worktree） |
| GPU | NVIDIA GeForce RTX 4090, 24 GiB (24564 MiB), UUID GPU-842abb9a |
| Driver | 595.58.03 |
| PyTorch CUDA runtime | 13.0 |
| CPU cgroup 有效 | ~12 核 (cpu.max=1200000 100000) |
| RAM cgroup 有效 | ~90 GiB |
| SSD | XFS /dev/md127, 50G (32G available) |
| Python | 3.12.13 |
| torch | 2.11.0+cu130 |
| vLLM | 0.23.0 |
| LMCache | 0.4.7 |
| 模型 | Qwen3-4B, snapshot `1cfa9a7208912126459214e8b04321603b3df60c` |

完整环境：`tmp/native-p0-clean-20260714-200632/environment-preflight.txt`

## 测试结果

### 1. 单元测试

```bash
python -m pytest tests/test_saver -q
```

**结果：208 passed in 20.20s** — 新增 7 项持久化集合/事件对账测试，全部通过。

工件：`01-unit.log`

### 2. clean off 三级基线

```bash
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --connector-mode saver-offload --workload tier_stress \
  --model Qwen/Qwen3-4B --model-path "$MODEL_4B" \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --output-len 4 \
  --lmcache-cpu-gb 0.25 --saver-ssd-gb 4 \
  --mlt-mode off --port 18921 --output-dir "$ROOT/02-tier-off"
```

| 门禁 | 实际 | 判定 |
|------|------|------|
| metrics_git_dirty | **false** | ✅ |
| metrics_git_commit | 22cd883 | ✅ |
| num_errors | 0 | ✅ |
| exact_match | true | ✅ |
| demote_count | 194 (>0) | ✅ |
| promote_count | 8 (>0) | ✅ |
| ssd_write_bytes | 457,703,424 (>0) | ✅ |
| ssd_read_bytes | 18,874,368 (>0) | ✅ |
| external_hit_tokens | 128 (>0) | ✅ |

三级链路 GPU→CPU→SSD→CPU→GPU 在 clean worktree 上确认。

工件：`02-tier-off/`

### 3. 三运行持久化与定点 corruption ✅ 全部通过

```bash
python experiments/run_persistence_gate.py \
  --model Qwen/Qwen3-4B --model-path "$MODEL_4B" \
  --output-root "$ROOT/03-persistence-gate" --ssd-root "$SSD" \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --output-len 4 \
  --cpu-gb 0.25 --ssd-gb 4 --port 18922
```

**`persistence_gate.json` status: `passed`, completed_stage: `run3-corrupt`**

#### 逐项门禁

| 门禁 | 实际 | 判定 |
|------|------|------|
| status | passed | ✅ |
| completed_stage | run3-corrupt | ✅ |
| run1 exact | true | ✅ |
| run2 exact | true | ✅ |
| run3 exact (corrupted) | true | ✅ |
| run1 key/files | 202/202 | ✅ |
| run2 首次 load 早于首次 store | 是 (ts: ...78457 < ...63226) | ✅ |
| run2 reused keys | 总计112；首次store前94 | ✅（数量更正） |
| run2 external_hit_tokens | 1632 (>0) | ✅ |
| 事件账本对账 | completed=204, skipped=0, evicted=0, rejected=0 | ✅ |
| corrupt_key | `59309ae7d7a5f100f7a20022030abaa8b0969e6d8635e57ebeb64bf9204e9d4c:g0` | ✅ |
| corrupted_path | 指向实际 .saver 文件 | ✅ |
| quarantine | 1 个 `.bad` 文件 | ✅ |

#### 事件级关键证据

- **跨服务复用**：run2共从run1 SSD成功load 112个key，其中94个在首次物理store之前完成；时序门禁通过。
- **集合扩充**：run1 初始 202 个 key → run2 新增 204 个 key → 最终 406 个 key/文件。`skipped_existing=0` 表示没有重复物理发布（已存在的 key 未被重新写入）。
- **定点 corruption**：从run1成功load事件中选取目标key，翻转最后1 byte。run3先产生`checksum_mismatch`拒绝并把旧payload移入quarantine，随后重算并有效重发布同一key；请求exact。
- **事件账本一致**：completed_store(204) + 初始(202) = 最终 SQLite 索引(406) = 物理文件(406)，无缺漏或多余。

工件：`03-persistence-gate/`（含 `persistence_gate.json`、`MANIFEST.sha256`、run1/run2/run3 子目录）

### 4. clean MLT auto/on 功能复验

全部使用 `--kv-cache-dtype bfloat16`，与 off 基线相同的模型和压力。

#### 4.1 mlt-mode=auto

| 指标 | 值 | 判定 |
|------|-----|------|
| metrics_git_dirty | **false** | ✅ |
| metrics_git_commit | 22cd883 | ✅ |
| requested / **effective** | auto / **mlt** | ✅ |
| logical_dtype | torch.bfloat16 | ✅ |
| storage_dtype | torch.int8 (canonical byte page) | ✅ |
| quant_mode | 0 (非量化) | ✅ |
| layout | HND | ✅ |
| exact_match | true | ✅ |
| 请求 | 17/17, 0 错误 | ✅ |
| demote / promote | 202 / 10 | ✅ |
| ssd_read / ssd_write | 23,592,960 / 476,577,792 | ✅ |
| GPU→CPU engine | mlt (3 批次: 8+86+108 blocks) | ✅ |
| CPU→GPU engine | 无成功事件 | ❌ |
| load_count / external_hit_tokens | 0 / 0 | ❌ |

**判定：只通过MLT资格检查和D2H，不通过MLT双向/外部恢复门禁。`promote_count`仅说明SSD数据进入CPU层，不能替代物理GPU回填。**

#### 4.2 mlt-mode=on

| 指标 | 值 | 判定 |
|------|-----|------|
| metrics_git_dirty | **false** | ✅ |
| requested / **effective** | on / **mlt** | ✅ |
| logical_dtype | torch.bfloat16 | ✅ |
| storage_dtype | torch.int8 | ✅ |
| quant_mode | 0 | ✅ |
| exact_match | true | ✅ |
| 请求 | 17/17, 0 错误 | ✅ |
| demote / promote | 190 / 7 | ✅ |
| ssd_read / ssd_write | 16,515,072 / 448,266,240 | ✅ |
| external_hit_tokens | 128 | ✅ |
| GPU→CPU engine | mlt (3 批次: 8+86+96 blocks) | ✅ |
| CPU→GPU engine | mlt (1 批次: 8 blocks) | ✅ |

**严格门禁（`on`）通过 CUDA guard roundtrip、MLT D2H/H2D 双向实际执行、exact recovery 和全部门禁，无 fallback。**

### MLT 分类总结

| 模式 | Requested | Effective | Guard | D2H | H2D | exact | 状态 |
|------|-----------|-----------|-------|-----|-----|-------|------|
| off | off | native (disabled) | N/A | native | native | ✅ | clean 基线 |
| auto | auto | **mlt** | ✅ | **mlt** | - | ✅ | **仅资格+D2H；双向失败** |
| on | on | **mlt** | ✅ | **mlt** | **mlt** | ✅ | **clean 复验通过** |

### 诊断性能注记

所有运行在 `SAVER_LOAD_VERIFY=1` 下，单样本，非正式性能配置。以下数字仅供诊断参考，不得作为性能或收益结论：

| 模式 | cold TTFT | warm TTFT | throughput |
|------|-----------|-----------|------------|
| off | 127.8 ms | 202.5 ms | 2081 tok/s |
| auto (MLT) | 153.1 ms | 162.9 ms | 2111 tok/s |
| on (MLT) | 132.0 ms | 260.0 ms | 2255 tok/s |

## 成立与不成立的结论

### 可以成立

1. **clean 三级链路**：commit `22cd883`、`metrics_git_dirty=false`、17/17 exact、全部门禁通过。
2. **三运行持久化与定点 corruption 全部通过**：跨服务总复用112 key、首次store前94 key，事件/索引/文件三账一致，目标key checksum rejection、quarantine、有效重发布和exact。
3. **clean MLT `on`双向功能验证**：BF16逻辑dtype、canonical int8 byte page、`effective=mlt`、CUDA guard、D2H/H2D和external recovery均通过。
4. **208 单元测试无回归**。

### 不能成立

1. **正式性能或 MLT 收益**：`SAVER_LOAD_VERIFY=1` 是功能配置，单样本不足以比较。
2. **多 GPU/TP/PP/多 KV group**：仅在 world_size=1 验证。
3. **非 Qwen 模型**：仅 Qwen3-4B。
4. **ENOSPC/cancel/crash 故障注入**：尚无服务级 hook。
5. **MLT `auto`双向恢复**：本轮没有H2D完成事件，仍需使用新的硬门禁重跑。

## 修改

无源码修改。所有测试在 clean commit `22cd883` 上运行。

## 原始工件

- 路径：`tmp/native-p0-clean-20260714-200632/`
- Manifest：`tmp/native-p0-clean-20260714-200632/MANIFEST.sha256`（488 个文件）
- 子目录：
  - `environment-preflight.txt`
  - `01-unit.log` — 单元测试
  - `02-tier-off/` — clean off 三级基线
  - `03-persistence-gate/` — 持久化+corruption（`persistence_gate.json` status=passed）
  - `04-mlt-auto/` — MLT auto (clean, effective=mlt)
  - `04-mlt-on/` — MLT on (clean, effective=mlt)

## 剩余风险与下一步

1. 使用`--require-mlt-roundtrip`重跑`auto`；若没有H2D，必须按失败保留工件，不能归因于telemetry。
2. 功能硬门禁稳定后，再关闭`SAVER_LOAD_VERIFY`做重复性能诊断。
3. 多模型、多拓扑和ENOSPC/cancel/crash故障注入矩阵。
