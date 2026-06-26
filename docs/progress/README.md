# 进度记录索引

## 阶段记录

| 文件 | 覆盖 |
|------|------|
| 001-008 | 早期阶段：仓库初始化→模拟器→vLLM验证→Connector→payload→matrix→v2控制面→数据面 |
| `009-saver-on-lmcache.md` | SAVER-on-LMCache改造：插件系统、Ghost+FTRL强化、multi_layer默认启用、高压benchmark、可观测系统 |

## 最新进展（2026-06-27）

### 驱逐管线全面修复
- coordinator 用 SAVERCatalog 替代 TieredStorageManager，消除双账本
- Ghost+FTRL在线学习闭环（ghost=8, FTRL=8）
- 三级全链路打通（eviction=8, demote=8）
- 32MB CPU pool (HotMigrate式) 强制频繁驱逐

### Benchmark重构
- 4种workload：prefix_reuse / tier_stress / prefix_bomb / anchor_loop
- multi_round 5轮学习
- 全部比赛指标采集（性能/系统开销/创新/工程质量）
- 绝对指标报告

### 代码审查与修复
- _drop_payload_block 方法名修复
- SAVER_DIMS 单一定义（消除3处重复）
- Ghost sets 衰减机制
- 死代码清理
- coordinator 滞后锁移除

## 验证口径

```bash
python -m pytest -q                                          # 39 passed
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl
python src/runtime/saver_bench.py --workload tier_stress --connector-mode saver-v2 --wsl
```
