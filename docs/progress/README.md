# 进度记录索引

本目录保留压缩后的阶段性成果记录。原始逐日/逐功能记录已归档到`archive/legacy/docs/progress/`。

## 阶段记录

| 文件 | 覆盖范围 |
| --- | --- |
| `001-baseline-and-simulator.md` | 仓库初始化、模拟器、trace、WSL环境和版本冻结。 |
| `002-vllm-lmcache-validation.md` | Qwen/vLLM、APC、LMCache、KVevents和serve benchmark基线验证。 |
| `003-connector-v1-and-policy.md` | 旧proj21_connector、驱逐/加载/预取/压缩策略和Stage2/Stage3收敛。 |
| `004-real-system-repair.md` | runtime审计、tag pipeline修复、真实系统闭环和三级存储重构。 |
| `005-payload-and-hit-path.md` | SAVER payload pipeline、file payload正命中、worker回填和manifest口径。 |
| `006-benchmark-matrix.md` | 50配置benchmark矩阵、优化结果和可用对比口径。 |
| `007-native-v2-control-plane.md` | 自有v2 runtime、catalog/movement/policy控制面和v2 smoke入口。 |
| `008-v2-dataplane-and-packed.md` | v2内存store、GPU copy adapter、C++/CUDA扩展、correctness修复和direct packed保存。 |
| `009-saver-on-lmcache.md` | SAVER-on-LMCache改造：插件系统、Ghost+FTRL强化、multi_layer默认启用、高压benchmark、可观测系统。 |

## 当前验证口径

```bash
python -m pytest tests/test_saver -q          # 36 passed
python -m pytest -q                            # 36 passed, 38 warnings
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18930
```

最近验证（2026-06-27）：
- `python -m pytest -q`：36 passed，38 warnings（8个测试文件）。
- `multi_layer_kv_transfer` CUDA round-trip：3/3 passed，byte-exact匹配，已默认启用。
- Ghost+FTRL在线学习闭环：验证通过，权重确实随ghost命中更新。

## 当前待办

1. 重跑默认数据面完整矩阵benchmark（含vLLM APC和LMCache基线）。
2. SSD长压测（用tier_stress workload触发全链路）。
3. 消融实验（Ghost off / FTRL off / SSD off / Gate off）。
4. 系统开销报告。
5. 比赛PPT和演示视频。
