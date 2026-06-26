# 003 Connector V1 and Policy Path

## 覆盖原始记录

- `011-stage2-summary.md`
- `012-proj21-connector-phase1.md`
- `013-eviction-strategies.md`
- `014-loading-policy-implementation.md`
- `015-prefetch-policy-implementation.md`
- `016-compression-strategies.md`
- `019-stage3-complete.md`

## 阶段成果

旧`proj21_connector/proj21_policy`路线完成了ConnectorV1雏形和驱逐、加载、预取、压缩等策略模块。该阶段把SAVER从模拟器策略推进到vLLM可插拔接口，验证了请求级metadata、块级生命周期、策略评分和缓存复用的基本闭环。

策略侧形成了多个候选方向：基于成本的驱逐、加载排序、预取时机、压缩/稀疏化和跨策略协调。这些内容为后续自有runtime提供了算法素材，但旧实现分散在`src/policy`和`src/runtime/proj21_*`中，和当前三级存储主线存在重复。

Stage3时曾形成阶段性完整链路，但仍偏策略兼容层，真实KVpayload保存、加载和GPU回填能力不足，不能作为最终比赛主线。

## 当前状态

- 旧策略兼容代码已归档到`archive/legacy/src/policy/`和`archive/legacy/src/runtime/`。
- 当前主线以`src/saver/`自有三级存储系统和`src/integration/vllm/`连接器为准。
- 旧策略文档仅作为消融实验和算法说明参考。
