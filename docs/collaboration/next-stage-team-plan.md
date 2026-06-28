# 下一阶段队伍分工和任务清单

日期：2026-06-27（更新）

## 总目标

在比赛材料定稿前，交付一条可复现、可解释、有消融证据的SAVER-on-LMCache三级存储系统：

1. 正确性：真实Qwen+vLLM smoke exact match ✅。
2. 性能：有待重跑的默认v2矩阵和LMCache/vLLM基线对比。
3. 系统性：策略引擎+可观测+消融开关就绪，SSD长压测待做。
4. 协作：每人有明确可提交产物。

## 已完成的系统改造（2026-06-27）

| 项目 | 负责人 | 状态 |
|------|--------|------|
| `multi_layer_kv_transfer` CUDA round-trip + 默认启用 | 高致远 | ✅ 完成 |
| Ghost+FTRL在线学习闭环修复 | 高致远 | ✅ 完成 |
| 强制定期驱逐 | 高致远 | ✅ 完成 |
| SAVER-on-LMCache插件系统 | 高致远 | ✅ 完成 |
| SAVERMetrics可观测系统 | 高致远 | ✅ 完成 |
| 高压Benchmark框架 | 高致远 | ✅ 完成 |
| 全部文档更新 | 高致远 | ✅ 完成 |

## 当前任务看板

| 优先级 | 任务 | 负责人 | 状态 |
| --- | --- | --- | --- |
| P0 | 用当前默认数据面重跑v2 smoke | 高致远 | 待做 |
| P0 | 完整矩阵benchmark（5模×6长×4GPU×3出） | 高致远 | 待做 |
| P1 | SSD长压测（tier_stress全链路） | 李金轩 | 待做 |
| P1 | 消融实验（Ghost/FTRL/SSD/Gate off各配置） | 李金轩 | 待做 |
| P1 | 实验图表和结果分析 | 沈茜琳 | 待做 |
| P2 | 系统开销报告 | 李金轩、沈茜琳 | 待做 |
| P2 | 压缩/稀疏化调研摘要 | 沈茜琳 | 待做 |
| P2 | PPT和视频脚本 | 三人 | 待做 |

## 当前验证平台

- **开发**：WSL2 RTX 4060 Laptop 8GB
- **正式benchmark**：AutoDL云电脑 RTX 4090 24GB + 90GB RAM 原生Linux

## 风险控制

- 如果`multi_layer_kv_transfer`在真实Qwen smoke中仍exact_match=false，则恢复BatchedCppCopyAdapter为默认（代码已就绪）。
- 如果SSD长压测不稳定，报告中只写CPU主路径+SSD代码路径验证。
- 如果benchmark时间不足，优先保留baseline、SAVER默认、一个消融和一个系统开销表。

## 每日协作规则

1. 开始前`git status --short --branch`和`git pull --ff-only`。
2. 不修改vLLM源码。
3. commit message使用`feat:`/`fix:`/`test:`/`docs:`前缀。
4. 任何真实收益结论必须写清楚环境、命令、commit和指标。
