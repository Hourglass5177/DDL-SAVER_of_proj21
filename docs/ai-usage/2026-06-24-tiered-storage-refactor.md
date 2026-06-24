# 2026-06-24：三级存储系统重构 + 8队竞品调研 + 评测系统修复

- 使用者：高致远
- AI工具：Claude Code

## 人工工作

- 决策方向：从LMCache策略插件升级为自有三级存储系统
- 调研指导：指定8支其他队伍的项目路径，要求深入分析
- 架构设计：确定src/saver/+src/integration/的模块划分
- 决策参数：CPU容量、SSD容量、水印阈值、驱逐间隔
- 问题定位：save_kv_layer跨进程序列化崩溃的根因分析

## AI辅助

- 8队竞品分析：遍历HotMigrate/Dogeheads/KVCacheManager等全部项目源码
- 存储层代码生成：GPU/CPU/SSD tiers + 迁移账本 + 协调器 + 驱逐引擎
- vLLM API验证：确认KVConnectorBase_V1接口、BlockPool属性
- 边缘情况测试：8项边缘测试保证代码健壮性
- 文档更新：CLAUDE.md/README/AGENTS/handoff/development-plan/所有核心文档

## 复核

- 416测试全部通过，零回归
- SAVERConnector pass-through模式真实GPU验证通过（6/6成功）
- GPU↔CPU数据流（save_kv_layer）确认受阻于vLLM跨进程metadata序列化
- 所有vLLM API使用经实例级验证，无幻觉
