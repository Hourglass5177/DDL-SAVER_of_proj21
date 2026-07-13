# 011 系统审计与可信证据整改

## 阶段目标

2026-07-13 对当前主线做端到端审计，并在不依赖AutoDL的范围内修复控制面事务、payload完整性、SSD可靠性、在线学习反馈和benchmark证据链。详细问题、原因、方案和逐项状态见 `docs/analysis/2026-07-13-system-audit.md`。

首版审计提交为`a35b55e`，源码与测试整改提交为`fc982d6`。

## 稳定成果

- catalog/movement 从“先改状态再尽力排队”改为可回滚事务；过期job和旧generation不会静默留下中间态或删除有效源payload。
- 正命中统一要求scheduler可见、当前进程payload完整、worker all-layer/shape复核和GPU copy成功；跨请求last-token fallback被移除。
- block key以token内容为跨角色规范；物理GPU槽位和逻辑token位置分离。
- Ghost/eviction指标在真实物理动作成功后提交；在线权重按新增事件和位置组更新，算法口径收敛为负熵正则FTRL的乘法权重闭式实现。
- SSD具备allocator/ledger重建、原子index、live compaction和fail-closed语义；本地重启/容量/故障测试通过。
- benchmark具备run隔离、原子metrics、API usage token计数、物理hit口径、上下文N/A门禁、进程树采样和自有进程组清理。
- 第三方清单、许可证副本、AI交互摘要和协作文档同步更新。

## 验证结论

后续更正：本阶段旧WSL工件的`Qwen3-1.7B`只是报告标签，EngineCore实际加载默认Qwen3-0.6B；下述18/18只能保留为历史路径诊断。runner修复后的实际1.7B与三级链路门禁见`012-data-first-three-tier.md`。

- 本地全量单元测试165项通过，源码静态编译通过。
- WSL2 Qwen3-1.7B SAVER-first功能烟测：18/18 success、0 errors、exact match、7个完整CPU block/112tokens外部回填、无`.pt`文件增量。
- WSL不提供可靠的NVIDIA按进程显存数据，因此GPU peak仍是AutoDL留项；本阶段不产生性能收益结论。

## 阶段边界

本阶段关闭的是本地可证伪的正确性和证据基础设施问题，不等于关闭决赛验证。原生Linux MLT、真实NVMe压力、策略收益、系统开销、正式矩阵和上下文扩展必须在AutoDL以最终提交重新执行。历史矩阵继续保留为背景，但不得证明当前外部数据路径收益。
