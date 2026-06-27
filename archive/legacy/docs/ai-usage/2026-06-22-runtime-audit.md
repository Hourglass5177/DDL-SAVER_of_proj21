# 真实系统策略层全面审计与修复

- 日期：2026-06-22
- 负责：高致远（人工决策和复核）

## AI使用场景

两轮逐策略审计，对照模拟器策略层（~6500行）和真实系统层（~1160行），发现并修复了15个问题。

## 主要发现和修复

- P0严重：is_decode_phase恒True、tag元数据流断裂（MetadataRegistry方案）、Connector事件缺失
- P1高优：新增4种驱逐策略（CompletionAware/FreqGuard/LRU-2/GDSF，17种总计）、save_policy实现、AdaptiveLoad反馈闭环、52个新测试
- P2中优：on_evict重定义合并、预取类型检查、异常日志
- P3低优：connector docstring补全、duck-typing重构、权重归一化修复
- 额外发现：HybridEviction排序方向Bug（升序→降序）、cost维度反转

## 人工复核

所有策略逻辑已与模拟器逐行对照验证，288测试通过。MetadataRegistry方案的选择基于LMCache tags机制的分析（tags需通过request_configs传入，connector侧无法直接注入）。

## 后续注意

冒烟测试时重点验证MetadataRegistry的tag回退是否生效（观察LMCache日志），以及不同驱逐策略配置下的行为差异是否可观测。
