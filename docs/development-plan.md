# 开发计划

日期：2026-06-30　　|　　85 passed

## 当前原则

SAVER-on-LMCache主线：LMCache提供存储管线（数据面），SAVER提供策略引擎（控制面）。核心差异化：Ghost+FTRL在线学习驱逐、三级全链路、KV Cache压缩、可解释8维评分、8种workload含3种对抗模式。

## P0：核心系统 ✅

- `python -m pytest -q`：85 passed
- **驱逐管线全面修复**：coordinator用SAVERCatalog替代TieredStorageManager，消除双账本
- **Ghost+FTRL闭环已激活**：Ghost=27, FTRL=9, eviction=8 (ctx=1024 gpu=0.35 multi_round)
  - GhostTracker/FTRLLearner 改为 class-level 共享单例 (BUG 13)
  - BUG 12: rsplit 截断 block_hash 已修复
  - BUG 10+11: matrix 缩进错误已修复
- **三级全链路**：GPU→CPU驱逐 + CPU→SSD降级均已触发验证
- **GPU 饱和策略**：max_model_len 缩紧到 clen+olen+64，max_num_seqs 动态计算 (cap=24)，GPU 利用 90-95%
- **动态 filler 计数**：`_compute_filler_counts` 根据实际硬件容量自适应
- **512MB CPU pool**强制频繁驱逐
- exact_match 在 gpu≥0.45 ctx=1024 时通过，高 ctx 时有待改善
- **packed payload默认启用**：v2 save端直接写`KV_2LTD` contiguous buffer，避免`wait_for_save`二次pack阻塞
- **multi_layer_kv_transfer默认路径收敛**：原生Linux默认启用MLT但同步等待完成；WSL2默认关闭；异步MLT仅通过`async_multi_layer_transfer=true`做消融

## P0.5：KV Cache压缩 ✅

队友沈茜琳开发。已接入save/load管线。

- 4种量化方法：per_tensor / per_channel / per_token / kivi_asymmetric
- 3种精度：8-bit / 4-bit / 2-bit
- 4种预设：per_tensor / kivi(默认) / aggressive / fast
- 端到端验证：exact_match=true，冷TTFT仅+4%开销
- 46个专项测试 + bench_compression_speed.py全量speed/quality benchmark

## P1：Benchmark ✅

- **8种workload**：prefix_reuse / tier_stress / prefix_bomb / anchor_loop / multi_round / prefix_fork / recency_trap / hot_prefix_then_noise
- **15段手写技术filler**替换机械重复文本
- **Qwen3 tokenizer精确计量**替换字符÷4估算
- 3种对抗模式
- 矩阵GPU清理修复（进程树保护，多配0 crash）
- 全部比赛指标采集 + 绝对指标报告
- **60配置矩阵已完成**：0 errors, 5 OOM skips
- `--compression` flag + 4种preset
- `experiments/EXPERIMENT_GUIDE.md` 完整实验操作手册

## P2：团队协作 ✅

- **李金轩加载策略**：已合并（ghost语义修复、pin同步、条件APC、线程安全、batch transfer）
- **沈茜琳压缩模块**：已合并并接入管线
- **高致远系统主线**：驱逐管线、benchmark、GPU copy adapter、Ghost+FTRL 激活

## P3：消融实验（Ghost+FTRL 已激活，可进行）

```
基准: multi_round, ctx=1024, gpu=0.35
变体: Ghost+FTRL关 / 准入门控关 / 强制驱逐关 / 纯LRU / 压缩关
```

## P4：比赛材料（进行中）

- ✅ LMCache baseline 验证通过（smoke 22/22 + multi_round 106/106）
- ✅ 原生Linux全量矩阵（60 config, 0 errors）
- ✅ **Ghost+FTRL 在线学习闭环激活**（Ghost=27, FTRL=9）
- ⬜ 重新跑完整矩阵（BUG 10-13 修复后，Ghost+FTRL 已激活）
- ⬜ 系统开销报告 + 5维度对比
- ⬜ 比赛PPT + 演示视频

### 关键修复时间线（2026-06-29～30）

| 日期 | 修复 |
|------|------|
| 06-29 | BUG 9: AutoTokenizer hang（网络限制） |
| 06-29 | BUG 10+11: matrix 缩进错误 |
| 06-29 | BUG 12: rsplit 截断 block_hash |
| 06-29 | BUG 5/2/3: drain thread/resume key/max_model_len |
| 06-30 | GPU 饱和: max_model_len 缩紧 + max_num_seqs 动态 + filler 自适应 |
| 06-30 | **BUG 13: GhostTracker 跨实例共享 → Ghost=27** |

### 已知问题

- SAVER exact_match 在 ctx≥2048 时全部 False（LMCache 全部 True）
- admission gate 始终 0/0 — 准入门控未正确触发
- SAVER 在 gpu≤0.40 时 exact_match 丢失 — 需要更多 KV 空间供 FTRL 学习
- 异步MLT零同步路径仍可能在云端请求阶段hang，默认已回退为同步MLT以优先保证正确性

## 不做

- 不修改vLLM源码
- 不把LMCache策略插件收益写成SAVER收益
- 不用TTFT比（统计幻觉）
