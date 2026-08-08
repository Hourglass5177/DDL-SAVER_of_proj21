# DDL-SAVER

DDL-SAVER 是 MustSaveDDL 队参加 2026 年全国大学生计算机系统能力大赛 `proj21` 的三级
KV Cache 系统。目标是在 vLLM 上统一控制 GPU、CPU 与 SSD 之间的保留、降级、提升和丢弃，
以更大的可复用上下文和更高的实际 goodput 为最终评价标准。

## 架构

```text
canonical workload -> native runner -> vLLM
                                      |
                          GPU APC admission/victim hook
                                      |
                              SAVER coordinator
                               /             \
                    CPU SharedOffloadRegion   run-scoped SSD
```

- vLLM 继续拥有 GPU/CPU allocator、ref count 和物理槽生命周期。
- SAVER 的 `chain` 策略选择 `keep / demote / drop`，vLLM 应用动作后回传真实 victim。
- CPU primary 使用 vLLM 的 `SharedOffloadRegion`。
- SSD 是当前服务内的 staging tier，只发布完整 KV block；读取通过长度、key/group 和 CRC32 后
  才提交 CPU，再由 vLLM 完成 GPU load。
- `lru` 是同数据面的公平基线，`chain` 是唯一候选模式。
- 物理命中只统计真实完成的 GPU-local APC、CPU load 和 SSD promotion；目录、catalog 与策略
  事件都不算命中。

锁定的 vLLM 0.23.0 GPU APC victim/admission hook 已实现。首轮固定点证明 CPU second-touch frontier
不能直接充当 GPU admission；当前修复把 GPU 完整块 admission 与 CPU staging 解耦，chain 只控制
真实 victim。CPU→SSD staging 与 second-touch exchange 已有原生物理行为记录，但旧固定点因
workload、phase barrier 和指标口径问题已冻结性能结论。当前 canonical suite 有十个互补点，覆盖
tier 增长压力、conversation 暂停恢复、agent 分支、稳定/冷热、渐进 drift、长文档 RAG、突发
多租户 recall 和真实 base/LoRA 模型切换。最新验证状态与重新运行 A/B 的限制见
[当前状态](docs/current-status.md)。

## 快速开始

```bash
python -m pytest tests/test_saver -q
python -m experiments.workload_generation --list
python -m src.runtime.native_runner --help
```

原生运行需要 Linux、CUDA、vLLM 0.23.0 和本地模型快照。完整命令见
[复现说明](docs/reproduction.md)。

## 目录

- `src/integration/vllm/offloading/`：CPU/SSD 数据面与策略适配。
- `src/saver/engine/`：chain 与 tier-exchange 核心。
- `src/runtime/native_runner.py`：唯一原生 runner。
- `src/runtime/competition_metrics.py`：容量、可持续 RPS、goodput 与比赛 scorecard。
- `experiments/workload_generation/`：canonical parent-chain workload。
- `tests/test_saver/`：当前数据面与策略的聚焦测试。
- `docs/contest/`：比赛原始要求。
- `docs/ai-usage/`、`docs/references/`、`third_party/`：AI 与第三方来源披露。

历史方案、失败候选和旧证明材料只保留在 Git 历史中，不占用活跃工作树。
