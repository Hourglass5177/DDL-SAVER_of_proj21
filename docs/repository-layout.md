# 仓库布局

| 路径 | 用途 |
|---|---|
| `src/integration/vllm/offloading/` | OffloadingSpec、CPU/SSD manager、策略 adapter、生命周期与原始事件 |
| `src/saver/engine/` | LRU/reuse-prefix Regret2、prefix closure、逻辑 resident index 与 tier 事务 |
| `src/runtime/native_runner.py` | 单点 canonical 原生服务、arrival replay、formal event barrier、结果封存 |
| `src/runtime/native_profile.py` | 从注册 workload/模型/环境构造和复核 common runtime profile |
| `src/runtime/registered_workload.py` | 代码重生成注册 point，并绑定 trace/manifest/event identity |
| `src/runtime/native_inputs.py` | 输入 snapshot、注册 workload 与直接对象比较 |
| `src/runtime/benchmark_arms.py` | `saver`、`lmcache`、`native`、`vllm_apc` 的唯一系统 registry |
| `src/runtime/business_matrix.py` | 8+2 × 四系统 progressive-capacity 计划与直接字段 resume |
| `src/runtime/scenario_scorecard.py` | 逐场景五指标 scorecard、连续容量边界与 raw recomputation |
| `src/runtime/native_diagnostics.py` | 单次 native run 的延迟与 GPU hook 辅助诊断 |
| `src/runtime/workload_identity.py` | tokenizer/APC/data-plane 精确身份与高基数落盘聚合 |
| `experiments/run_business_benchmark.py` | 唯一 business matrix driver；scratch、执行顺序、pin 和 scorecard |
| `experiments/workload_generation/business_*.py` | 8+2 注册 IR、拓扑、压力注入、容量轴与 compiler |
| `experiments/workload_generation/materialize.py` | v3 canonical tokenizer 物化与流式 event 输出 |
| `experiments/traces/README.md` | trace 生成、输入 bytes 和 formal/probe 边界说明 |
| `patches/vllm/` | 锁定 vLLM 版本的窄 GPU APC hook 补丁 |
| `tests/test_saver/` | 当前 runtime、矩阵、scorecard 与数据面的聚焦测试 |
| `docs/benchmark-evidence.md` | 正式输入、事件、运行记录与原始指标重算合同 |
| `docs/business-workloads.md` | 8+2 场景、五指标、渐进容量轴与矩阵命令 |

结果、模型、临时 workload 和 scratch 不提交到仓库；矩阵 output root 必须位于仓库外。新增代码应归入
上述所有权，不创建第二套 runner、catalog、profile、payload store 或 scorecard authority。

active-KV 是独立 +1 赛道，不作为 business matrix 的隐藏 arm、场景或容量倍率。
