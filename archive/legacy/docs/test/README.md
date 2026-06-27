# docs/test/ — 测试与Benchmark文档索引

## 核心文档

| 文件 | 内容 |
|------|------|
| [benchmark-matrix.md](benchmark-matrix.md) | **全量Benchmark测试矩阵**：8驱逐×4加载×4场景×3到达=384组，分批执行计划 |
| [data-format.md](data-format.md) | Benchmark JSON输出字段说明、到达调度格式、场景生成参数 |
| [results-catalog.md](results-catalog.md) | 历史benchmark结果索引、策略性能排序、已知结论 |

## 测试基础设施

| 文件 | 行数 | 说明 |
|------|------|------|
| `../src/runtime/proj21_lmcache_bench.py` | 588 | 主力Benchmark工具：CORPUS文本+到达调度+并发+资源监控+基线对比 |
| `../src/runtime/proj21_serve_benchmark.py` | 532 | 补充Benchmark：prefix模式+比赛全部指标 |
| `../src/runtime/proj21_eviction_stress.py` | 452 | 驱逐压力测试：模拟器5场景映射 |
| `../scripts/run_full_benchmark.sh` | 111 | Shell批跑编排器：策略×场景×GPU矩阵 |
| `../scripts/run_proj21_eviction_smoke.sh` | 92 | 逐策略烟测（17种全量） |

## 单元测试

| 文件 | 行数 | 测试内容 |
|------|------|---------|
| `../../tests/test_runtime_policy.py` | 817 | 真实系统策略层（17驱逐+7加载+4预取）mock测试 |
| `../../tests/test_cost_model.py` | 139 | 成本模型校准验证（auto-detect+B_TOK公式） |
| `../../tests/test_eviction.py` | 437 | 模拟器基础驱逐策略 |
| `../../tests/test_eviction_phase1.py` | 393 | 模拟器Phase1经典算法 |
| `../../tests/test_eviction_phase2.py` | 614 | 模拟器Phase2生产+Phase3增强 |
| `../../tests/test_loading.py` | 785 | 模拟器12种加载策略 |
| `../../tests/test_prefetch.py` | 646 | 模拟器12种预取策略 |
| `../../tests/test_traces.py` | 191 | Trace场景生成器验证 |
| `../../tests/test_cli.py` | 81 | 模拟器CLI接口 |
| `../../tests/test_memory.py` | 62 | 内存层级模型 |

**总计：10文件，4165行，313个测试用例**

## 实验脚本

| 文件 | 行数 | 说明 |
|------|------|---------|
| `../../experiments/run_ablation.py` | 733 | 模拟器消融框架（驱逐×加载×场景矩阵） |
| `../../experiments/run_compression_experiments.py` | 739 | 压缩/量化实验矩阵 |
| `../../experiments/validate_inference_quality.py` | 699 | 压缩质量实机推理验证 |
| `../../experiments/demo_byte_capacity.py` | 167 | Byte-Capacity A/B对比demo |

## 配置文件

| 文件 | 说明 |
|------|------|
| `../../configs/proj21_restricted.yaml` | 资源受限测试配置（gpu=0.25） |
| `../../configs/lmcache_cpu.yaml` | LMCache CPU后端（chunk=256, CPU=2GB） |
| `../../configs/lmcache_file.yaml` | LMCache文件后端（disk=5GB） |

## 相关设计文档

| 文件 | 说明 |
|------|------|
| `../eviction-strategy-plan.md` | 驱逐策略完整设计（21种分类） |
| `../trace-scenarios.md` | Trace场景参数和访问模式 |
| `../kv-event-schema.md` | 统一KV事件schema（8种事件） |
| `../plan/next-steps-priority.md` | 下一步优先级计划 |
| `../analysis/hybrid-underperformance.md` | Hybrid退化根因分析 |
