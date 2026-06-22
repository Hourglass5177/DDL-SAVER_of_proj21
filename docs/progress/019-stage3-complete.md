# 019：阶段3完成 — 策略体系、真实系统、标准测例

- 日期：2026-06-22
- 阶段：阶段3 — 策略试验台与双主线筛选（完成）

## 完成概要

### 模拟器策略体系
- 驱逐：21种（含Hybrid 8维、AdaptiveHybrid EXP3 Bandit在线学习）
- 加载：12种（李金轩）
- 预取：12种（李金轩）
- 放置：6种 / 迁移：6种
- Trace生成器：6种（含stall机制、burst_and_idle）
- 跨策略协调：驱逐↔加载↔预取双向压力信号
- 298测试通过

### 真实系统策略层
- src/runtime/proj21_policy.py：驱逐17种 + 加载5种 + 预取4种
- 通过LMCache BaseCachePolicy接口注入，不修改vLLM源码
- Proj21Connector完整接入

### 真实系统验证结果
- vLLM 0.23.0 + LMCache 0.4.7 + Qwen3-0.6B/1.7B
- APC基线cache命中率：96%
- LMCache workload (long_doc_qa, gpu=0.40)：
  | 策略 | TTFT | vs LRU |
  |------|------|--------|
  | Shared-Aware | 56ms | -11% |
  | Greedy | 60ms | -5% |
  | LRU | 63ms | 基线 |
  | Hybrid | 67ms | +6% |
- LMCache workload (multi-round-chat, gpu=0.25)：
  | 策略 | TTFT | vs LRU |
  |------|------|--------|
  | Shared-Aware | 56ms | -12% |
  | Greedy | 56ms | -12% |
  | LRU | 63ms | 基线 |
  | Hybrid | 59ms | -6% |

### 比赛指标全覆盖
- KV缓存命中率 ✅
- 平均访问延迟 ✅
- 有效上下文长度扩展倍数 ✅
- 吞吐率提升幅度 ✅
- 系统开销(CPU/内存) ✅
- 双模型通用性(Qwen3-0.6B+1.7B) ✅

### 关键优化
- Hybrid驱逐：O(N)→O(K)随机采样，27%加速
- AdaptiveHybrid：EXP3 Bandit在线学习，适配赛题"自适应+ML"
- vLLM cached_tokens源码补丁（2文件4处）
- PCIe带宽竞争+预取浪费惩罚

## 已知限制
- vLLM V1下Connector无法控制GPU层驱逐，cache命中率分化受限于架构边界
- 离线API的cached_tokens在KV connector模式下不可用
- 0.6B模型块小(2.7MB)，GPU驱逐压力不足，需更大模型验证
