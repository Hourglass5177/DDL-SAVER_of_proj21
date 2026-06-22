# 018：第三轮审计修复+烟测基础设施

- 日期：2026-06-22
- 阶段：阶段3 Phase 2补充

## 完成内容

### 第三轮逐策略审计

使用多agent并行探索，系统对比模拟器（21种驱逐）和真实系统（17种驱逐）的算法实现，发现9处差异。

### 算法修复（9项）

| # | 策略 | 问题 | 修复 |
|---|------|------|------|
| 1 | PhaseAware | 缺少解码层检测 | 添加三层结构（finished→decode→prefill） |
| 2 | CostAware | reload_cost用token_count | 改为带宽感知成本模型 |
| 3 | Hybrid | cost+size维度重复 | cost改为带宽成本，size改为1-token_count/max_tc |
| 4 | Hybrid | S_phase未规范化 | 除以max_ts归一化到[0,1] |
| 5 | AdaptiveHybrid | 缺少奖励机制 | 幽灵条目过期时按0.3系数奖励维度 |
| 6 | AdaptiveHybrid | 按命中更新权重 | 改为按驱逐次数更新 |
| 7 | Greedy | 缺少陈旧层 | 添加access_count<=1的陈旧层 |
| 8 | FIFO | 陈旧条目不清理 | while+pop模式主动清理 |
| 9 | LFU/SharedAware/PrefixChain | 决胜项不稳定 | 添加迭代顺序作为稳定LRU决胜项 |

### 烟测基础设施

- `src/runtime/proj21_eviction_smoke.py`：逐策略烟测脚本，接受--eviction-policy参数
- `scripts/run_proj21_eviction_smoke.sh`：遍历17种策略的shell编排脚本
- 结果输出到`experiments/results/eviction_smoke_*.jsonl`

### 新增测试

10个边缘情况测试：PhaseAware解码层、Greedy陈旧层、FIFO清理、LFU/SA/PC决胜项、AdaptiveHybrid奖励和触发器

## 验证结果

- `python -m pytest tests/ -q`：**298 passed**，0失败，零回归
- 所有修改通过AST语法检查

## 烟测执行

```bash
# 单策略测试
python src/runtime/proj21_eviction_smoke.py --eviction-policy hybrid

# 全17种策略
./scripts/run_proj21_eviction_smoke.sh
```
