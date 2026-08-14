# 仓库布局

| 路径 | 用途 |
|---|---|
| `src/integration/vllm/offloading/` | OffloadingSpec、CPU/SSD manager、策略 adapter、prefix-closure 生命周期桥、I/O 与事件 |
| `src/saver/engine/` | chain survival、Regret2 在线专家、prefix-closure index、逻辑 resident index 与 tier exchange |
| `src/runtime/native_runner.py` | canonical 原生服务、arrival replay、结果与物理指标 |
| `src/runtime/workload_identity.py` | tokenizer/APC/data-plane 精确 workload 身份与高基数落盘聚合 |
| `src/runtime/benchmark_arms.py` | LRU、原二专家 Regret2、三专家 SAVER 的唯一注册合同 |
| `src/runtime/evidence_binding.py` | native profile、输入快照、执行证据与结果内容封印 |
| `src/runtime/competition_metrics.py` | 容量/RPS 边界、SLO goodput 与比赛汇总 |
| `src/runtime/prefix_reuse_metrics.py` | 连续 prefix / scatter reducer |
| `experiments/run_competition_metrics.py` | 只编排同一 native runner 的固定点和正式边界 |
| `experiments/workload_generation/business_*.py` | 8+2 注册业务 IR、拓扑、压力注入、容量轴与编译器 |
| `experiments/workload_generation/materialize.py` | v3 canonical tokenizer 物化与流式 event 输出 |
| `patches/vllm/` | 锁定 vLLM 版本的最窄 GPU APC hook 补丁 |
| `tests/test_saver/` | 当前活跃状态机的聚焦测试 |
| `docs/contest/` | 比赛原始材料 |
| `docs/benchmark-evidence.md` | 正式实验身份、内容完整性和 trust-anchor 边界 |
| `docs/business-workloads.md` | 8+2 场景、实验轴、全局时钟与容量指标合同 |

工作树不保存 legacy、archive、analysis、handoff、可再生结果、模型或临时日志；历史过程由 Git 保存。
`AGENTS.md` 与 `CLAUDE.md` 是忽略的本地协作规范。

新增代码应进入上述现有所有权，不创建第二套 runner、catalog、payload store、策略 adapter 或指标
authority。GPU hook 的 vLLM 补丁单独放在明确的 vendor/patch 边界，避免把整份上游源码混入主包。

`prefix_closure.py` 只拥有有界、提交后的逻辑前缀关系；`prefix_closure_adapter.py` 只把 GPU/CPU/SSD
生命周期转换为 ready 状态和 shadow telemetry。默认 `off` 时不创建该索引；`shadow` 不得调用 live
feedback 或改变任何放置动作。
