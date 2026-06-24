# 新对话启动Prompt

```
请先按顺序阅读以下文件，建立项目全貌认知：

## 必读（按顺序）
1. CLAUDE.md — 项目说明、工作原则
2. docs/handoff/current.md — 完整交接文档
3. docs/handoff/common-mistakes.md — 40+条易错点速查（必读！第11章尤其重要）
4. docs/development-plan.md — 模块划分、分阶段工作流
5. docs/design.md — 架构设计
6. docs/plan/current-status-and-action-plan.md — 现状与行动指南
7. docs/plan/full-chain-gpu-control-research.md — GPU全链路调研

## 补充参考
8. docs/plan/vllm-offloading-gpu-integration.md — vLLM OffloadingConnector方案
9. docs/test/benchmark-matrix.md — 当前测试矩阵
10. docs/plan/saver-algorithm-design.md — SAVER算法设计文档

## 环境
- 分支：gzy（gzy/develop/main三支对齐）
- WSL2, RTX 4060 Laptop 8GB, CUDA 13.2
- conda activate proj21-vllm
- vLLM 0.23.0, LMCache 0.4.7, Python 3.12

## 核心变更（2026-06-24）

**三级存储系统重构**：我们正在将SAVER从LMCache策略插件升级为自有的GPU/CPU/SSD三级异构存储系统。
- 新代码在 `src/saver/`（存储层+评分引擎+协调器）和 `src/integration/`（vLLM连接器）
- 已有LMCache路径保留在 `src/policy/` 和 `src/runtime/`，可正常工作
- benchmark通过 `--connector-mode` 切换：`lmcache`（默认）、`saver`（新）、`offload`（实验）

## 其他队伍参考（在 ../Others/KV项目/）
- HotMigrate（最成熟）：自有存储层+vLLM集成，已跑通数据流
- Dogeheads/KVHC：6硬件后端+MLP预测，自评83/100
- 3384：3角色分工，清晰的热力评分+SSD测量

## 当前瓶颈
GPU↔CPU数据流（save_kv_layer→start_load_kv）：vLLM跨进程metadata序列化。
HotMigrate通过9个vLLM源码patch解决，我们尚未找到零修改方案。

## 工作原则
- 不修改vLLM源码
- commit用feat:/fix:/test:/docs:前缀，禁止Co-Authored-By/Claude/AI字样
- 中文思考和回复
- Git密码：toomanyDDLs555（gitlab.eduxiji.net, HTTPS）
```
