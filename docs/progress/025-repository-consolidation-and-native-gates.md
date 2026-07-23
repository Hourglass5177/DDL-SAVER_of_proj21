# 仓库收敛、证据加固与原生最小门禁

> 本文件记录`ad14a7a`仓库收敛检查点。其后shared-flight/partial-prefix生产证据缺口已在
> [026-service-gate-evidence-producers.md](026-service-gate-evidence-producers.md)本地闭合；
> 原生Linux结论仍以最新交接和工件为准。

## 阶段目标

本阶段不运行最终性能矩阵，而是收敛多轮开发留下的重复入口、生成工件、失效脚本和证据旁路，
把仓库恢复为一条可维护的`saver-offload`主路径，并为后续原生Linux定点验证建立严格、
可失败、不会伪造结论的门禁。

详细审计、停止条件和后续原生顺序见
[`docs/analysis/2026-07-22-repository-consolidation-and-native-gates.md`](../analysis/2026-07-22-repository-consolidation-and-native-gates.md)。

## 仓库与入口收敛

- 删除76个已跟踪的生成结果、旧图表、失效矩阵、一次性demo、危险全局清理脚本、零消费者
  事件模型、未接入LMCache插件和过时云端prompt；总差异约删除2.89万行。
- `experiments/results/`只保留占位文件，`experiments/final_result/`改为忽略目录；撤销的历史
  性能结果不再从README或活跃脚本进入比赛结论。
- 删除旧`--matrix`、`--final-matrix`、`--compression-matrix`、`--quick`和`--tag`入口；
  多连接器四项指标只由`run_competition_metrics.py`编排。
- 正式主路径只使用`saver-offload`；`saver-v2-legacy`只保留历史正确性回归。旧服务级压缩
  会在异常时静默回退未压缩存储，因此运行入口已退休，legacy connector收到压缩配置会明确
  启动失败。量化与质量算法仍保留，后续只能接入主SSD完整块codec边界。
- 新增`check_repository_hygiene.py`，静态拒绝重新跟踪本地规范、生成工件、退休入口和并行
  数据面；README、design、repository-layout、reproduction、第三方和AI使用说明已同步。

## 数据与证据合同加固

- SSD store/load事件补齐job和完成key身份；ENOSPC在run批次、restart单key和提交阶段分别按
  真实失败集合记账，completed、普通skip和resource-skipped保持互斥。
- 预期故障判定允许有证据的后续重试恢复，但拒绝故障前发布、重试前外部命中、集合重叠和
  无序“store/load/GPU”事件拼接；三级链必须满足同key、正时间戳和因果顺序。
- shared-flight判定绑定同一job、完整key集合、单次物理SSD读、等待者先加入、SSD读取先于
  flight完成及最终状态归零。缺生产侧并发快照时报告`unsupported/N/A`。
- partial-prefix判定绑定request、promotion job、SSD load和GPU完成，要求连续完整块、开放
  tail和token三账一致。当前生产侧未暴露逻辑位置/首缺口快照，严格结论保持unsupported。
- raw metrics、request samples、persistence shards、policy telemetry和capacity samples统一
  使用流式JSONL对象读取；坏行、非对象或编码错误不再被静默跳过。
- 正式goodput与capacity每个point必须绑定资格门禁的同一clean commit；dirty、提交不一致或
  缺少资格身份直接失败，不得进入边界搜索。
- trace v2 manifest新增arrival profile与arrival process一致性检查；connectivity-only只按
  物化manifest原始到达率运行一个点，不搜索RPS、不跨模式比较、不形成性能结论。
- 单配置输出目录使用原子owner sentinel占有。两个进程误用同一显式目录时只有一个运行可
  获得写权限；所有result、status、raw metrics和manifest writer都会复核owner。

## 测试治理

pytest新增`legacy`、`native_toolchain`和`gpu`标记。完整集合仍是默认；推荐快速主路径只排除
冻结数据面和本机不可用工具链，不减少断言。混合的runtime控制面文件按node分类，仍被主路径
使用的admission、backing和policy feedback测试不会误标为legacy。

本阶段最终本地验证：

```bash
python -m pytest tests/test_saver -q
# 561 passed in 19.22s

python -m pytest tests/test_saver --collect-only -q
# 561 collected

python -m pytest tests/test_saver --collect-only -q \
  -m "not legacy and not native_toolchain and not gpu"
# 434 selected, 127 deselected

python -m compileall -q src experiments scripts tests
python src/runtime/saver_bench.py --help
python experiments/run_native_data_gates.py --help
python experiments/run_competition_metrics.py --help
python scripts/check_repository_hygiene.py
git diff --check
# 全部退出码0
```

未参与实现的独立auditor复核了正式commit绑定、严格JSONL、故障/shared-flight时间因果、
压缩fail-closed和output owner，并用两个真实进程争用同一输出目录；未发现新的P0/P1/P2问题。

测试数量由此前阶段的491增加到561，主要来自run/restart事务、故障集合、shared-flight因果、
partial-prefix、trace v2、工件完整性、正式commit绑定和测试分类回归；本轮删除的是失效
`pre_strategy_baseline`测试，不以减少测试数量为目标。

## 证据边界与下一步

本阶段没有运行WSL/GPU、云端原生Linux、goodput搜索、容量边界、最终矩阵或性能消融。上述
结果只证明本地代码合同、入口和静态完整性，不证明当前提交的三级恢复、MLT、并发恢复、
partial-prefix或性能收益。

后续必须先补两项生产侧只读证据：

1. 固定同prefix并发请求的shared-flight最终manager/staging状态快照。
2. partial-prefix恢复的逻辑block positions、首个recompute gap和token-LCP快照。

短写、队列饱和和crash-phase仍无安全服务hook，必须保持`unsupported/N/A`。上述缺口闭合并
形成clean远端提交后，才按计划在原生Linux运行最小run/restart、故障、并发、partial和一次
低压力connectivity；最终性能矩阵继续冻结。
