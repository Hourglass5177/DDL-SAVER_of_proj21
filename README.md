# DDL-SAVER：面向AI推理负载的异构KVCache存储管理

2026年全国大学生计算机系统能力大赛操作系统设计赛OS功能挑战赛道，赛题`proj21`。

DDL-SAVER = Data-Driven Layered Scenario-Adaptive Versatile Eviction, Reloading and Reduction。

## 当前主线

SAVER-on-LMCache：以LMCache成熟存储管线为数据面，以SAVER自有Ghost+FTRL在线学习策略引擎为控制面，构建可解释、可消融、面向AI推理负载的单机三级KVCache存储管理系统。

早期模拟器、LMCache策略插件、旧benchmark和旧测试已经归档到`archive/legacy/`。

核心目标：

- 在GPU显存、CPU内存、SSD外存之间管理KVCache。
- 保存sealed KV block，跳过open tail。
- 通过vLLM `KVConnectorBase_V1`实现外部prefix命中和worker侧KV回填。
- 不修改vLLM源码。
- Ghost+FTRL在线学习驱逐策略，8维可解释评分。

## 当前状态（2026-06-27）

最近验证：

```bash
python -m pytest -q
# 36 passed, 38 warnings (8个测试文件)

python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18930
# 12/12 success, exact_match=true, pt_files_added=0
```

当前默认`saver-v2`数据面：

- save路径：`CpuTensorPayloadStore`在layer保存时直接写入`KV_2LTD`packed CPU buffer。
- load路径：`multi_layer_kv_transfer`（LMCache C++/CUDA内核，默认启用）从packed buffer批量回填GPU；fallback为`BatchedCppCopyAdapter`（C++ cudaMemcpyAsync）。
- 策略引擎：Ghost追踪器+FTRL在线学习+8维评分，强制定期驱逐确保持续反馈信号。
- 可观测性：`SAVERMetrics`单例采集save/load/eviction/ghost/FTLR全链路指标。

### 关键进展（2026-06-27）

| 项目 | 状态 |
|------|------|
| `multi_layer_kv_transfer` CUDA round-trip测试 | ✅ 3/3 passed，byte-exact匹配，已默认启用 |
| `BatchedMemcpyAdapter` 修复 | ✅ ctypes+cudaMemcpyAsync替代LMCache bug |
| Ghost命中→FTRL在线学习闭环 | ✅ on_access不再丢弃ghost结果 |
| 强制定期驱逐 | ✅ 每50步驱逐5%，确保ghost反馈 |
| SAVERFTRLCachePolicy（LMCache插件） | ✅ 注册到LMCache POLICY_MAPPING |
| SAVERStorageBackend（LMCache插件） | ✅ StoragePluginInterface完整实现 |
| SAVERMetrics可观测系统 | ✅ 单例接入全链路热路径 |
| 高压Benchmark框架 | ✅ tier_stress/prefix_bomb/long_context |

## 当前目录

| 路径 | 作用 |
| --- | --- |
| `src/saver/` | 自有三级存储系统、runtime控制面、数据面、策略引擎、telemetry |
| `src/saver/lmcache_plugin/` | SAVER-on-LMCache插件：CachePolicy + StorageBackend |
| `src/integration/vllm/` | vLLM Connector适配层 |
| `src/runtime/saver_bench.py` | 真实smoke和benchmark入口 |
| `src/runtime/saver_pressure_bench.py` | 高压benchmark（tier_stress/prefix_bomb/long_context） |
| `tests/test_saver/` | 当前主线有效测试（8文件，36用例） |
| `configs/saver_lmcache.yaml` | SAVER-on-LMCache配置 |
| `docs/plan/` | 改造升级计划 |
| `archive/legacy/` | 旧路线代码和文档归档 |

本地接手文件不进远程仓库（`.gitignore`忽略）。

## 环境

```bash
conda activate proj21-vllm
python --version  # Python 3.12
python -m pip show vllm lmcache torch
# vLLM 0.23.0, LMCache 0.4.7, PyTorch 2.11/CUDA 13
# WSL2 RTX 4060 Laptop 8GB
```

WSL2注意：

- `nvidia-smi`使用`/usr/lib/wsl/lib/nvidia-smi`。
- 多次启动vLLM后如GPU显存残留，先`fuser -k /dev/nvidia*`。

## 常用命令

```bash
# 启动检查
git status --short --branch
python -m pytest tests/test_saver -q

# 全量测试
python -m pytest -q                          # 36 passed

# v2 smoke
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl --port 18930

# 高压benchmark
python src/runtime/saver_pressure_bench.py --workload tier_stress --wsl

# SSD闸门
python src/runtime/saver_ssd_gate.py
```

## 当前边界

- `multi_layer_kv_transfer`已通过独立CUDA round-trip测试，默认启用，fallback为BatchedCppCopyAdapter。
- 旧LMCache策略插件和模拟器结果不能写成自有三级存储收益。
- vLLM APC的`cached_tokens`不能替代SAVER命中率。
- 比赛提交不应包含本地handoff/agent文件。
- SSD长压测和完整矩阵benchmark仍待完成。

## 下一步

1. 重跑当前默认数据面完整矩阵benchmark（含vLLM APC和LMCache基线）。
2. SSD长压测和状态一致性检查。
3. 消融实验（Ghost off / FTRL off / SSD off / Gate off）。
4. 系统开销报告。
5. 比赛PPT和演示视频。
