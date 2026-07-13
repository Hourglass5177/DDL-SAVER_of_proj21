# 2026-07-13 AutoDL 正式基线测试交接

> **2026-07-13 更正**：本条目的原始摘要与工件矛盾，不得按“正式基线”引用。SAVER-first 两次运行实际均有 `load_count=7`、`external_hit_tokens=112` 且 `exact_match=false`；四基线中的 `native` 与 `apc` 当时语义相同；MLT/no-MLT 只有单次保存侧诊断，不能得出5倍恢复收益。权威更正见 `docs/analysis/2026-07-13-autodl-baseline.md`，本文件保留原文用于追踪误判来源。

## 范围与决定

- 在 AutoDL RTX 5090 32GB + Qwen3-4B 上完成正式基线测试
- 核心发现：SAVER 外部恢复路径在当前硬件上从未触发（load_count=0），RTX 5090 显存充足导致 vLLM APC 在 GPU 内覆盖所有复用
- exact_match 在 gpu_util=0.65 下失败（两次独立复现），gpu_util=0.40 下通过
- SAVER-v2 冷 TTFT 显著高于 lmcache-cpu（6-11×），原因为 save 路径开销在无外部恢复需求时成为纯负担

## 涉及文件

- 报告: `docs/analysis/2026-07-13-autodl-baseline.md`
- 交接: `handoff/gzy/2026-07-13-autodl-baseline.md`
- 索引: `handoff/gzy/README.md`

## 测试结果摘要

### 已通过
- 静态门禁: compileall + 165 pytest passed
- SSD 设备门禁: 随机读 88.8μs/block, 顺序带宽 1302 MB/s
- 四基线: ctx=1024/2048 全部 exact_match=true
- MLT A/B: MLT default 冷 TTFT 733ms vs no_mlt 3619ms (5×)
- Ghost+FTRL: 活跃（ghost_hits 141-3237）
- Admission: 正常 accept/reject

### 未通过/未完成
- SAVER-first exact_match: false (gpu_util=0.65, 两次复现)
- SSD 三级链路: demote_count=0, promote_count=0
- 外部恢复: load_count=0 (所有运行)
- GPU 显存采样: 失效 (gpu_mem_delta_mb=2.0)
- ctx=4096: 超时未完成
- expansion-sweep: 挂起
- 策略消融/压缩矩阵: 因 load_count=0 未执行

### 原始工件
- RUN_ROOT: `tmp/saver_bench/autodl-20260713-174138-2d8d3e466136/`
- 测试 commit: `2d8d3e46613681f2a915e5c3b0c1f12e7b60b457`

## 尚未关闭

- 外部恢复路径（load_count=0）：需更小 GPU 或更大模型
- exact_match=false at gpu_util=0.65：需定位恢复路径 bug
- SSD 降级触发条件不明：需确认 CPU 池压力阈值
- FlashInfer 不兼容 RTX 5090 (Blackwell sm_120)
- GPU 显存采样失效（A15）
- 所有 P0/P1 问题见报告 section 9

## 下一步

1. 团队成员复核报告和原始数据
2. 决策：是否需更换硬件（更小 GPU/更大模型）以验证外部恢复路径
3. 修复 exact_match=false 问题后再运行完整矩阵
4. 更新 README/设计文档时引用本次测试 commit 和限制条件
