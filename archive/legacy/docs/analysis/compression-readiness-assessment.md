# 压缩/稀疏化工作支撑度评估

日期：2026-06-23 | 评估对象：沈茜琳的压缩/稀疏化研究方向

## 结论：模拟器层面Ready，真实系统层面Blocked

| 层面 | 状态 | 说明 |
|------|------|------|
| 模拟器 | ✅ Ready | 4种量化方法、6种压缩策略、18条策略注册、字节容量模型、实验运行器 |
| 真实系统 | ❌ Blocked | 无压缩接口、无压缩钩子、无LMCache压缩集成 |

## 模拟器已有能力

- **量化方法**：per_tensor、per_channel、per_token、KIVI-asymmetric（int8/4/2）
- **热分级策略**：LRUGraded、HeatThresholdFixed/Dynamic、TierBoundCompression
- **精度评估**：MSE/MAE/余弦相似度/Frobenius误差
- **实验运行器**：`experiments/run_compression_experiments.py`（8个实验，6个场景）
- **关键结论**：per_tensor int8 是唯一跨分布安全的方法（余弦相似度>0.999）

## 真实系统缺口（阻塞项）

1. **无压缩接口**：`proj21_policy.py`无CompressionPolicy ABC，connector无压缩钩子
2. **无LMCache压缩集成**：LMCache有compression文档但从未调研
3. **无vLLM量化KV Cache集成**：文档链接存在但未验证
4. **无真实数据校准**：模拟器合成数据未与真实推理输出验证

## 推荐给沈茜琳的工作路径

### 立即可以做（0依赖）
- 运行`python experiments/run_compression_experiments.py --quick`
- 调研文献（SnapKV/H2O/token dropping），产出调研笔记
- 在模拟器中添加新量化方法或稀疏化策略原型

### 短期（需要李金轩/高致远配合1-2天）
- **P1**: 在`proj21_policy.py`中添加`Proj21CompressionPolicy`接口
- **P2**: 调研LMCache compression文档，集成到connector

### 中期（真实系统联调2-3天）
- 在真实系统上跑压缩benchmark验证精度影响
- 写组合消融实验（驱逐+加载+压缩）

## 比赛定位
压缩是开发计划中的"高风险加分主线"（阶段5），对应创新性15%评分。如果5天内无法接入真实系统，应在模拟器做完整消融并文档化为"已研究但未在真实系统集成"。