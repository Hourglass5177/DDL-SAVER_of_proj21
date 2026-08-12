# DDL-SAVER

DDL-SAVER 是 MustSaveDDL 队参加 2026 年全国大学生计算机系统能力大赛 `proj21` 的三级
KV Cache 系统。项目在锁定的 vLLM 0.23.0 上协调 GPU、CPU 与 SSD 的保留、降级、提升和丢弃，
目标是在真实服务约束下扩大可复用上下文、提高物理缓存命中与 goodput。

## 架构

```text
canonical workload -> native runner -> vLLM GPU APC
                                      |
                               SAVER coordinator
                                /             \
                     CPU SharedOffloadRegion   run-scoped SSD
```

- vLLM 始终拥有 GPU/CPU allocator、ref count、free queue 和物理槽生命周期。
- `lru` 是同数据面的公平基线；`chain` 是冻结的历史在线学习对照；Regret2 v1 保留冻结性能证据。
- `lru` 与 `chain` 使用 vLLM 原生 GPU LRU；`regret2` 仅在单 KV-group 模式注册锁定补丁提供的
  admission/victim 窄 hook，hybrid 模型保持原生路径。
- last-copy 与 source-slot 先完成有确定答案的三级放置；Regret2 只学习剩余的完整 group 动作，
  在 GPU、CPU、SSD 分别让 LRU 与 reuse-prefix 专家竞争。当前 feedback-v2 修复事务和成本归因，
  但没有达到性能晋级门槛，因此不是新的性能候选。
- CPU primary 使用 vLLM `SharedOffloadRegion`。SSD 只发布完整逻辑块，读取经 key/group、长度和
  CRC32 校验后一次提交 CPU，再由 vLLM 完成 GPU load。
- 物理命中只统计真实完成的 GPU-local APC、CPU load 和 SSD promotion；目录、catalog、策略事件
  与文件数量都不算命中。

480 请求长 trace 上，冻结 v1 的重复正式运行相对同 trace LRU 增加 `19.296%` 评分窗口连续物理
prefix，吞吐为 `100.044%`，mean/P95 TTFT 分别为 LRU 的 `107.198%/94.784%`。这是历史冻结证据，
不是 heldout、容量边界或多模型泛化结论。完整资格与停止条件见[当前状态](docs/current-status.md)。

## 快速开始

```bash
python -m pytest tests/test_saver -q
python -m experiments.workload_generation --list
python -m src.runtime.native_runner --help
```

原生运行需要 Linux、CUDA、vLLM 0.23.0 和本地模型快照。默认 `all` 物化 10 个 native 场景，
`--list` 共列出 22 个场景，其中 active-KV 与 Regret2 点必须显式选择。命令和公平 A/B 合同见
[复现说明](docs/reproduction.md)与[实验指南](experiments/EXPERIMENT_GUIDE.md)。

## 目录

- `src/integration/vllm/offloading/`：CPU/SSD 数据面、GPU hook adapter 与策略接线。
- `src/saver/engine/`：chain、Regret2、resident index 与 tier exchange。
- `src/runtime/native_runner.py`：唯一原生 runner。
- `src/runtime/competition_metrics.py`：容量、可持续 RPS、goodput 与比赛 scorecard。
- `experiments/workload_generation/`：canonical parent-chain workload。
- `tests/test_saver/`：当前数据面、策略和 workload 的聚焦测试。
- `docs/contest/`：比赛原始要求。
- `docs/ai-usage/`、`docs/references/`、`third_party/`：AI 与第三方来源披露。

历史方案、失败候选和旧证明材料只保留在 Git 历史中，不占用活跃工作树。
