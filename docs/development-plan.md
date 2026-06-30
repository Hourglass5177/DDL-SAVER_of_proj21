# 开发计划

日期：2026-07-01　　|　　87 passed

## 当前原则

SAVER-on-LMCache主线：LMCache提供存储管线（数据面），SAVER提供策略引擎（控制面）。核心差异化：Ghost+FTRL在线学习驱逐、三级全链路、KV Cache压缩、可解释8维评分。

## P0：核心系统 ✅

- `python -m pytest -q`：**87 passed**
- Ghost+FTRL闭环激活
- MLT D2H bulk save 启用
- 准入门控修复（BUG 22）
- SAVER load 路径验证通过
- 三级存储：GPU→CPU ✅ / CPU→SSD ✅ / SSD→CPU（高ctx触发）

## P0.5：KV Cache压缩 ✅

队友沈茜琳开发。已接入管线，per_tensor 8-bit 默认。

## P1：Benchmark ✅

- 8种workload含3种对抗模式
- Phase B 核心矩阵 128配置完成
- Phase C 压缩矩阵 80配置完成
- `--final-matrix` 决赛综合矩阵（上下文扩展）
- `--expansion-sweep` 上下文扩展倍数
- 4核心指标 + 5维度采集

## P2：团队协作 ✅

- 李金轩加载策略（MLT H2D、pin同步、batch transfer）
- 沈茜琳压缩模块
- 高致远系统主线（驱逐管线、benchmark、GPU copy adapter）

## P3：消融实验 ✅

multi_round ctx=2048 gpu=0.40：baseline / -ghost_ftrl / -admission / -force_eviction / -mlt

## P4：比赛材料

- ✅ Phase B/C 矩阵完成
- ✅ 消融实验
- 🔄 决赛矩阵（上下文扩展）
- ⬜ 对抗场景完整重跑
- ⬜ 数据可视化（队友）
- ⬜ 比赛PPT + 演示视频

## 关键修复时间线

| 日期 | 修复 |
|------|------|
| 06-29 | BUG 9-13: AutoTokenizer hang, matrix缩进, block_hash截断, GhostTracker共享 |
| 06-30 | BUG 14-18: Packed buffer, MLT kernel, admission, GPU饱和 |
| 06-30 | BUG 19: warmTTFT 25x + 低GPU exact_match |
| 06-30 | BUG 20: Ghost+FTRL 三重阻断 |
| 06-30 | BUG 21: load路径 + MLT D2H save + catalog (6项) |
| 07-01 | BUG 22: admission gate + SAVER load verify + benchmark tuning |
| 07-01 | 决赛冲刺：per_tensor压缩、--final-matrix、上下文扩展 |

## 不做

- 不修改vLLM源码
- 不把LMCache收益写成SAVER收益
- 不用TTFT比（统计幻觉）
