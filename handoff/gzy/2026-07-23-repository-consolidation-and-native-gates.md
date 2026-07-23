# 仓库收敛与原生门禁交接

> 后续shared-flight/partial-prefix生产证据实现见
> [2026-07-23-service-gate-evidence-producers.md](2026-07-23-service-gate-evidence-producers.md)；
> 本文件保留`ad14a7a`检查点事实，不覆盖后续状态。

## Scope

- 分支：`gzy`
- 起始提交：`24bf6aff4de1c8adcbe4c3d8c2a70785fe3d275d`
- 执行日期：2026-07-22至2026-07-23
- 长期计划：`docs/analysis/2026-07-22-repository-consolidation-and-native-gates.md`
- 稳定成果：`docs/progress/025-repository-consolidation-and-native-gates.md`

本轮完成仓库、入口、测试和证据合同整改，不运行最终矩阵。没有创建分支，没有修改安装的
vLLM/LMCache/PyTorch/CUDA，没有提交大型日志、模型、凭据或本地`AGENTS.md`/`CLAUDE.md`。

## 主要决定

1. `saver-offload`继续作为唯一新增数据面；legacy只做历史正确性回归。
2. 删除撤销结果和并行矩阵入口，正式四项指标只走统一competition runner。
3. 旧运行时压缩入口退休并fail-closed；算法保留，后续接主SSD完整块codec。
4. 所有正式point绑定资格门禁的同一clean commit；所有JSONL证据坏行即失败。
5. 故障、shared-flight、partial-prefix只接受job/key/request/时间因果闭合的物理证据。
6. 缺生产快照或安全hook时返回`unsupported/N/A`，不缩小工作负载或放宽断言。
7. 显式output目录通过原子owner sentinel防止双运行混写工件。

## 修改范围

- 清理：76个已跟踪文件，主要为生成结果、撤销图表、旧矩阵、一次性runtime脚本、
  `src/events/`、未接入LMCache plugin和过时prompt。
- 新增：`src/runtime/artifacts.py`、`experiments/run_native_data_gates.py`、
  `scripts/check_repository_hygiene.py`及对应测试。
- 数据面/指标：`offloading/ssd_tier.py`、`manager.py`、`metrics.py`补事件身份、失败集合和
  因果聚合。
- runner：`saver_bench.py`收敛CLI和工件目录；competition runner增加commit绑定、严格trace
  connectivity和JSONL门禁；persistence runner使用共享工件合同。
- 文档：README、advanced plan、design、reproduction、repository layout、实验指南、第三方
  和AI披露已同步；删除重复`docs/development-plan.md`。

## 本地验证

```bash
python -m pytest tests/test_saver -q
# 561 passed in 19.22s

python -m pytest tests/test_saver --collect-only -q
# 561 collected

python -m pytest tests/test_saver --collect-only -q -m legacy
# 109 selected

python -m pytest tests/test_saver --collect-only -q -m native_toolchain
# 18 selected

python -m pytest tests/test_saver --collect-only -q -m gpu
# 7 selected

python -m pytest tests/test_saver --collect-only -q \
  -m "not legacy and not native_toolchain and not gpu"
# 434 selected

python -m compileall -q src experiments scripts tests
python src/runtime/saver_bench.py --help
python experiments/run_native_data_gates.py --help
python experiments/run_competition_metrics.py --help
python scripts/check_repository_hygiene.py
git diff --check
# 全部退出码0
```

独立auditor对当前共享树进行只读复核，未发现新的P0/P1/P2问题，并以两个真实进程确认同一
显式output目录只允许一个owner。

没有生成原生运行工件，本轮不存在可上传的`MANIFEST.sha256`。上述命令不是原生Linux三级、
MLT、restart、故障、并发、partial-prefix或性能证据。

## 未完成与风险

- 本检查点形成时shared-flight和partial-prefix生产证据尚未闭合；后续已由
  `2026-07-23-service-gate-evidence-producers.md`完成本地实现与严格审计。
- short-write、确定性queue saturation和crash-phase没有安全hook。
- short-write、确定性queue saturation和真实crash仍为unsupported；云端原生最小门禁和
  低压力v2 trace connectivity仍待clean提交后执行。
- 正式goodput、容量边界、四项指标矩阵、策略/压缩/MLT收益和最终比赛结论继续冻结。

## 下一步

1. shared-flight与partial-prefix本地生产证据已在后续交接闭合。
2. 形成clean `gzy`提交后，云端只运行单元、短smoke、tier roundtrip、restart、
   已支持expected-fault、shared和partial门禁。
3. 前置门禁全部通过后只跑一个锁定v2低压力connectivity点；仍不运行最终性能矩阵。
