# 仓库布局

| 路径 | 用途 |
|---|---|
| `src/integration/vllm/offloading/` | OffloadingSpec、CPU/SSD manager、策略 adapter、I/O 与事件 |
| `src/saver/engine/` | chain survival、regret2在线专家、逻辑resident index与tier exchange |
| `src/runtime/native_runner.py` | canonical 原生服务、arrival replay、结果与物理指标 |
| `src/runtime/competition_metrics.py` | 容量/RPS 边界、SLO goodput 与比赛汇总 |
| `src/runtime/prefix_reuse_metrics.py` | 连续 prefix / scatter reducer |
| `experiments/run_competition_metrics.py` | 只编排同一 native runner 的固定点和正式边界 |
| `experiments/workload_generation/` | parent-chain IR 与 canonical tokenizer 物化 |
| `patches/vllm/` | 锁定 vLLM 版本的最窄 GPU APC hook 补丁 |
| `tests/test_saver/` | 当前活跃状态机的聚焦测试 |
| `docs/contest/` | 比赛原始材料 |

工作树不保存 legacy、archive、analysis、handoff、可再生结果、模型或临时日志。`docs/progress`
只保留比赛交付入口页，历史过程由 Git 保存。`AGENTS.md` 与 `CLAUDE.md` 是忽略的本地协作规范。

新增代码应进入上述现有所有权，不创建第二套 runner、catalog、payload store、策略 adapter 或指标
authority。GPU hook 的 vLLM 补丁单独放在明确的 vendor/patch 边界，避免把整份上游源码混入主包。
