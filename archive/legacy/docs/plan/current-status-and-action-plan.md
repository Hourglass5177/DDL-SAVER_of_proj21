# 现状分析、赛题对照与行动指南

日期：2026-06-24

> 2026-06-25覆盖说明：本文主体是旧审计行动指南。当前最新行动以[034：SAVER-v2正确性与数据面修复计划](../../plan/034-saver-v2-correctness-dataplane-repair.md)为准。本轮修复路线是先保证SAVER-v2生命周期、catalog、payload store、SSD迁移和copy adapter正确，再把packed/multi-layer GPU transfer作为显式opt-in性能实验打开。不得再把DeepSeek后续20个提交中的C++/LMCache-derived路径误写成默认稳定路径。

**状态覆盖说明**：本文记录2026-06-24早些时候的审计行动指南，部分内容已被后续三级存储重构推进覆盖。最新事实：测试数为428 passed；`src/saver/`自有三级存储系统和`SAVERConnector`文件载荷正命中/worker回填已经通过单元测试；当前最大缺口变为真实Qwen/vLLM端到端smoke和benchmark收益验证。接手时以`docs/handoff/current.md`和`docs/handoff/model-handoff.md`为准。

## 一、诚实现状

### 已具备

| 模块 | 内容 | 状态 |
|------|------|------|
| 模拟器 | 驱逐21+加载12+预取12+SAVER 5文件 | ✅ 完整 |
| LMCache真实系统 | 驱逐18+加载8+预取5，180组benchmark | ✅ 完整 |
| SAVER算法 | 模拟器+真实双轨，6大创新点，15个bug已修复 | ✅ 完整 |
| 测试 | 428 passed | ✅ 完整 |
| 评测指标 | 新增5个细粒度指标（warm_ttft_ratio等） | ✅ 完整 |
| GPU块保护 | request_finished + touch() + SAVER评分 | ✅ 新增 |
| CPU驱逐 | Proj21SAVERCachePolicy.evict() | ✅ LMCache路径 |
| OffloadingConnector | 概念验证通过 | ⚠️ 实验性 |
| SAVERConnector文件载荷 | sealed block保存、manifest正命中、worker KV回填 | ✅ 单元测试通过，待真实Qwen smoke |

### 关键缺口

| 缺口 | 评分影响 | 审计ID |
|------|---------|--------|
| **缺外部基线**（LMCache原生LRU） | 性能提升30% | FATAL-1 |
| **缺真实Qwen SAVERConnector smoke** | 证明自有三级存储可端到端工作 | 当前最高优先级 |
| 缺系统开销分析文档 | 系统开销20% | HIGH-9 |
| 缺P95延迟统计 | 性能提升30% | 审计指出 |
| 缺消融实验（SAVER组件逐项disable） | 性能提升30% | HIGH-10 |
| 磁盘层驱逐策略未注入SAVER | 完整性 | 新增 |
| 缺最终比赛材料（PPT+视频） | 初赛50%文档分 | 待办 |

### 浪费在什么地方

- GPU驱逐控制探索（3个commit）：试图在不修改vLLM源码的前提下控制GPU块池驱逐——**赛题不需要**。GPU层由vLLM框架管理，我们只需要管理跨层迁移。
- OffloadingConnector实验（2个commit）：换了套API做同样的事（CPU驱逐），增加了通用性证明但无实质收益。

## 二、赛题真实要求

重读赛题原文：

> "在资源受限的设备上，如何高效管理KV缓存，**将频繁访问的缓存数据保留在显存中，将不常访问的数据迁移到内存或外存中**"

核心动作是"保留"和"迁移"——不是"控制GPU驱逐"。

> "透明集成：无需修改主流推理框架（如vLLM...）的源代码"

vLLM的KVConnector、CachePolicy、spec_module_path都是**官方插件API**，用它们不算修改源码。

| 评分维度 | 权重 | 我们需要体现什么 | 当前状态 |
|---------|------|---------------|---------|
| 性能提升 | 30% | vs LRU/vLLM APC/LMCache默认的TTFT/吞吐提升 | ⚠️ 缺外部基线 |
| 系统开销 | 20% | CPU%/迁移延迟/额外内存 | ❌ 缺专项分析 |
| 通用性 | 20% | 多模型/多框架/不同硬件 | ⚠️ 仅Qwen3+LMCache |
| 创新性 | 15% | SAVER 6大创新点 | ✅ 已实现 |
| 工程质量 | 15% | 代码/文档/可复现 | ⚠️ 需最终整理 |

## 三、行动指南（按优先级）

### 🔴 立即（本周必须完成）

**1. 跑外部基线**
```bash
python experiments/run_batch_core.py --baseline-mode lmcache-cpu
```
产出LMCache原生LRU的TTFT/E2EL/cache数据，作为所有proj21策略的对照基线。
这是审计FATAL-1，缺了比赛直接被否定。

**2. 系统开销分析文档**
- 采集SAVER vs LRU的CPU占用、迁移延迟、额外内存消耗
- 用benchmark已有的CPU%/RSS数据做表格
- 分析SAVER策略计算开销（8维评分O(8K)、FTRL更新频率）

**3. 补齐磁盘层驱逐策略**
- LMCache DiskBackend已有默认LRU
- 在LMCache配置中添加`lmcache.max_local_disk_size`并启用
- 文档声明：CPU层用SAVER驱逐，磁盘层用LRU（注明架构边界）

### 🟡 重要（决赛前完成）

**4. 消融实验**
- SAVER全组件 vs 仅驱逐 vs 仅加载 vs 仅预取
- 用模拟器跑（快速），真实系统验证top组合
- 产出"每个组件贡献度"图表

**5. P95延迟统计**
- 修改benchmark输出per-request延迟
- 计算P50/P95/P99

**6. 最终比赛材料**
- 设计方案文档（基于design.md + eviction-strategy-plan.md整合）
- PPT（问题→方案→实验→结论叙事线）
- 演示视频（benchmark运行+结果解读）

### 🟢 加分（时间允许）

**7. SGLang烟雾测试**（通用性评分：多框架支持）
**8. 实验室4060Ti 16GB正式测试**（展示更大显存下的策略差异）
**9. 文档最终整理**（README、reproduction.md、references）

## 四、不需要做的事

- ❌ **不要再尝试控制vLLM GPU驱逐**：架构上做不到，赛题也不需要
- ❌ **OffloadingConnector路径深度开发**：LMCache路径已经完整，OffloadingConnector保留为通用性证明即可
- ❌ **继续调整benchmark压力参数**：Batch2配置（gpu=0.55, cpu=0.3, doc=2500）已验证有效，直接复用

## 五、项目定位一句话

**SAVER：一个面向LLM推理KV Cache的GPU-CPU-磁盘三级异构存储管理系统，通过训练无关的在线学习（FTRL+EG+幽灵追踪）实现跨层自适应驱逐、加载和预取优化。**
