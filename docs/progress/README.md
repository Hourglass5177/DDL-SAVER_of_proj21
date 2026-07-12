# 阶段性进展索引

本目录保留压缩后的项目进展记录。早期逐日记录、旧模拟器和旧策略实现已归档到`archive/legacy/`，当前目录只保留十个以内的阶段入口，便于评审快速理解项目演进。

## 阶段记录

| 文件 | 阶段 | 摘要 |
|------|------|------|
| `001-baseline-and-simulator.md` | 基线与模拟器 | 建立KVblock、tier和策略实验台 |
| `002-vllm-lmcache-validation.md` | vLLM/LMCache验证 | 跑通Qwen、vLLMAPC和LMCache基础环境 |
| `003-connector-v1-and-policy.md` | ConnectorV1 | 实现文件payload、BlockKey和初版策略 |
| `004-real-system-repair.md` | 真实系统修复 | 修复真实vLLM链路中的保存、命中和metadata问题 |
| `005-payload-and-hit-path.md` | payload与命中路径 | 建立正命中语义和真实回填检查 |
| `006-benchmark-matrix.md` | Benchmark矩阵 | 构建多模式、多workload和AutoDL测试流程 |
| `007-native-v2-control-plane.md` | v2控制面 | 引入catalog、movement和policy engine |
| `008-v2-dataplane-and-packed.md` | v2数据面 | 引入memory store、packed payload和GPUcopy adapter |
| `009-saver-on-lmcache.md` | SAVER-on-LMCache | 收敛为LMCache数据面思想+SAVER控制面的主线架构 |

## 当前状态

- 主线Connector：`SAVERConnectorV2`
- 主线测试：`python -m pytest tests/test_saver -q`，当前134 passed（新增 ghost_tracker + ftrl_learner 单元测试 35 个）
- 主线benchmark：`src/runtime/saver_bench.py`
- 核心文档：`README.md`、`docs/design.md`、`docs/reproduction.md`、`experiments/EXPERIMENT_GUIDE.md`
- 问题记录：`experiments/BENCHMARK_PITFALLS.md`

## 最新整理

2026-07-01完成仓库文档重整：

- README改写为比赛报告式项目说明，最终数据区先保留占位。
- 删除旧实验结果样例、agent说明文件和过期临时规划文档。
- 保留`archive/legacy/`作为历史参考，不再把早期探索文件混入主线。
- `docs/ai-usage/README.md`更新为AI辅助开发过程披露。

2026-07-01补充benchmark模型可配置能力：

- `saver_bench.py`区分逻辑模型ID、vLLM加载路径和served model name。
- 新增`--model-path`、`--served-model-name`和`configs/benchmark.yaml`中的`model_path/model_paths`说明。
- workload tokenizer和压力估算改为优先使用实际模型路径及推断出的KV几何。
