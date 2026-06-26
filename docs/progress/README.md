# 进度记录索引

本目录保留压缩后的阶段性成果记录，目标是用少量文档覆盖原先几十个碎片记录。原始逐日/逐功能记录已归档到`archive/legacy/docs/progress/`，需要查细节时回看归档。

## 阶段记录

| 文件 | 覆盖范围 |
| --- | --- |
| `001-baseline-and-simulator.md` | 仓库初始化、模拟器、trace、WSL环境和版本冻结。 |
| `002-vllm-lmcache-validation.md` | Qwen/vLLM、APC、LMCache、KVevents和servebenchmark基线验证。 |
| `003-connector-v1-and-policy.md` | 旧`proj21_connector`、驱逐/加载/预取/压缩策略和Stage2/Stage3收敛。 |
| `004-real-system-repair.md` | runtime审计、tagpipeline修复、真实系统闭环和三级存储重构。 |
| `005-payload-and-hit-path.md` | SAVERpayloadpipeline、filepayload正命中、worker回填和manifest口径。 |
| `006-benchmark-matrix.md` | 50配置benchmark矩阵、优化结果和可用对比口径。 |
| `007-native-v2-control-plane.md` | 自有v2runtime、catalog/movement/policy控制面和v2smoke入口。 |
| `008-v2-dataplane-and-packed.md` | v2内存store、GPUcopyadapter、C++CUDA扩展、correctness修复和directpacked保存。 |

## 当前验证口径

```bash
python -m pytest tests/test_saver -q
python -m pytest -q
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18930
```

最近验证：

- `python -m pytest -q`：33 passed，33 warnings。
- `saver-v2`smoke：12/12成功，exact match，`pt_files_added=0`。

## 当前待办

1. 给`multi_layer_kv_transfer`补独立CUDAround-trip测试，确认格式问题后再考虑默认启用。
2. 重跑directpacked默认v2小矩阵。
3. 做SSD长压测、消融实验和系统开销报告。
4. 准备比赛PPT和演示视频。
