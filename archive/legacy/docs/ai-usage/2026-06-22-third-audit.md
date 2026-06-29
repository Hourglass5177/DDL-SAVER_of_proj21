# 第三轮审计+烟测准备

- 日期：2026-06-22
- 负责：高致远（人工决策和复核）

## AI使用场景

第三轮逐策略算法对比审计（模拟器vs真实系统），使用多agent并行探索+Plan agent设计修复方案。联网搜索LMCache内部tags/request_configs/CacheEngineKey机制以验证MetadataRegistry方案。

## 主要发现和修复

- 修复1：PhaseAwareEviction添加解码层检测（三层匹配模拟器）
- 修复2：CostAwareEviction带宽感知成本模型（PCIe带宽×token大小）
- 修复3：HybridEviction cost+size维度去重（从重复变为独立维度）
- 修复4：HybridEviction S_phase规范化（除以max_ts）
- 修复5：AdaptiveHybrid添加奖励机制（正确驱逐的维度获得loss减免）
- 修复6：AdaptiveHybrid更新触发器改为驱逐次数（原为命中次数）
- 修复7：GreedyEviction添加陈旧访问计数层
- 修复8：FIFO陈旧条目清理
- 修复9：LFU/SharedAware/PrefixChain添加稳定LRU决胜项

## 新增资产

- 10个边缘情况测试（298测试通过）
- proj21_eviction_smoke.py（17种策略逐策略烟测脚本）
- run_proj21_eviction_smoke.sh（shell编排脚本）

## 人工复核

所有修复均与模拟器实现逐行对照，确保算法一致性。298测试全部通过，零回归。
