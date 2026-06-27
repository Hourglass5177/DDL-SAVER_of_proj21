# 开发计划

## 当前原则

SAVER-on-LMCache主线：LMCache提供存储管线（数据面），SAVER提供策略引擎（控制面）。核心差异化：Ghost+FTRL在线学习驱逐、三级全链路、可解释8维评分。

## P0：核心系统 ✅

- `python -m pytest -q`：39 passed，稳定通过
- 驱逐管线：coordinator-catalog统一 ✅，Ghost+FTRL闭环 ✅
- 三级全链路：GPU→CPU驱逐 + CPU→SSD降级 均触发 ✅
- exact_match=true（全部配置）
- multi_layer_kv_transfer：独立CUDA round-trip通过，已默认关闭（WSL2 CUDA hang）

## P1：Benchmark ✅

- 4种workload：prefix_reuse / tier_stress / prefix_bomb / anchor_loop
- 多轮multi_round（5轮）支持ghost累积
- 32MB CPU pool (HotMigrate式) 强制频繁驱逐
- 全部比赛指标采集：性能(30%)、系统开销(20%)、创新(15%)、工程质量(15%)
- 绝对指标报告（冷TTFT、温TTFT、吞吐、CPU RSS、ghost/FTRL/eviction/demote）

## P2：消融矩阵（队友策略层稳定后）

```
基准: multi_round, ctx=4096, gpu=0.45
变体: Ghost+FTRL关 / 准入门控关 / 强制驱逐关 / 纯LRU
```

## P3：比赛材料

- 系统架构图 + 实验表 + 消融证据 + 系统开销报告
- PPT + 演示视频
- 第三方边界 + AI使用披露

## 不做

- 不修改vLLM源码
- 不把LMCache策略插件收益写成SAVER收益
- 不用TTFT比（统计幻觉）
