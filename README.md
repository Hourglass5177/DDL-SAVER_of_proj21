# DDL-SAVER：面向AI推理负载的异构存储管理系统优化（proj21）

> **D**ata-**D**riven **L**ayered **S**cenario-**A**daptive **V**ersatile **E**viction, **R**eloading and **R**eduction

2026年全国大学生计算机系统能力大赛-操作系统设计赛(全国)-OS功能挑战赛道，赛题`proj21`。

## 项目目标

在GPU显存、CPU内存和外存之间构建**三级异构存储系统**，管理KV Cache的驱逐、加载和预取。

## 当前进度

- ✅ **三级存储系统**：`src/saver/` GPU/CPU/SSD三层存储（21文件~1320行），自有SAVERConnector
- ✅ **模拟器**：驱逐21种/加载12种/预取12种，6种trace生成器
- ✅ **LMCache路径**：驱逐18种/加载8种/预取5种，180组benchmark数据
- ✅ **SAVER算法**：模拟器+真实系统双轨，6大创新点，15个bug已修复
- ✅ **Benchmark**：180组（Batch1 72+Batch2 108），8项指标+5个新指标
- ✅ **测试**：**416个**，全部通过
- 🔧 GPU↔CPU数据流：待突破（跨进程metadata序列化）
- 🔧 实验室4060Ti 16GB正式测试

## 关键文档导航

| 文档 | 说明 |
|------|------|
| [docs/design.md](docs/design.md) | 架构设计 |
| [docs/development-plan.md](docs/development-plan.md) | 开发总规划 |
| [docs/handoff/current.md](docs/handoff/current.md) | 当前交接文档 |
| [docs/plan/current-status-and-action-plan.md](docs/plan/current-status-and-action-plan.md) | 现状与行动指南 |
| [docs/plan/full-chain-gpu-control-research.md](docs/plan/full-chain-gpu-control-research.md) | GPU全链路调研 |

## 快速开始

```bash
# 模拟器
python -m src.simulator.cli --list-traces

# 自有三级存储系统（--connector-mode saver）
python src/runtime/proj21_lmcache_bench.py \
  --workload long-doc-qa --policy proj21-lru --connector-mode saver \
  --model Qwen/Qwen3-1.7B --gpu 0.55

# LMCache路径（--connector-mode lmcache，默认）
python src/runtime/proj21_lmcache_bench.py \
  --workload long-doc-qa --policy proj21-saver --load-policy saver-load

# 测试
python -m pytest tests/ -v
```
