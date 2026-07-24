# 阶段一：基础研究与旧主线演进

本报告压缩原`001`至`013`阶段记录。逐字历史可通过Git查看；其中实现和性能结论不能覆盖
当前`saver-offload`主线。

## 完成内容

- 建立GPU、CPU、SSD三级KV缓存模拟器、workload和策略抽象。
- 调研并验证vLLM Connector、LMCache、Qwen和WSL/原生Linux运行环境。
- 先后实现`SAVERConnector`和`SAVERConnectorV2`，探索内容key、payload、catalog、packed
  KV布局、GPU copy、MLT和在线策略接口。
- 发现并修复过catalog/payload双账本、scheduler/worker实例隔离、层序错位、重复`.cpu()`、
  假命中、错误指标和Ghost反馈断链等问题。
- 确立“不修改vLLM源码、完整payload才算命中、策略不直接改数据面”的长期原则。

## 被取代的内容

- 旧connector、catalog、movement、payload store和独立storage manager均已退休。
- 早期模拟器、`.pt`文件路径、APC-first结果和未固定trace的性能数值不得用于决赛结论。
- 旧“8维权重/FTRL收益”“上下文扩展”“命中率”等结论缺少当前物理证据，已撤销。
- `saver-v2-legacy`不再是CLI或诊断入口，不得恢复第二套主数据面。

## 延续到当前的成果

- GhostTracker、在线权重、确定性LRU和`PolicySignals`/`SAVERDecision`演化为共享策略层。
- LMCache的公开MLT能力只在`mlt_handler.py`以显式adapter复用。
- 压缩量化算法保留为离线模块，等待从当前主SSD codec边界接入。

当前事实见[当前状态](../current-status.md)和[设计文档](../design.md)。
