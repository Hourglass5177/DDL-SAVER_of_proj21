# 进度记录索引

## 最新进展（2026-06-27深夜）

### 驱逐管线全面修复
- coordinator-catalog统一（消除双账本），Ghost+FTRL闭环，三级全链路
- 32MB CPU pool，block级驱逐聚合，ratio 50%
- 矩阵GPU清理修复（3轮杀+pgrep），8/8通过

### MLT内核改进
- CPU slot mapping、专用CUDA stream、set_device、无静默fallback
- WSL2 hang确认（WDDM驱动限制），原生Linux自动启用

### 李金轩加载策略合并
- ghost语义修复（save≠eviction）、pin同步、条件APC、线程安全

## 验证
```bash
python -m pytest -q  # 39 passed
```
