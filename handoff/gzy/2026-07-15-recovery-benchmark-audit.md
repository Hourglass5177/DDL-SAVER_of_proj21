# 2026-07-15 恢复正确性与基准审计交接

## Scope

复核DeepSeek优化前基线，定位`out=128`、不公平矩阵、`no_admission`和context sweep
问题；修复runner、workload、编排器、测试和长期文档。起点commit为`4243fb9`。

## 决策

- `out=128`旧失败不是SAVER特有数据损坏：vLLM官方CPU offload复现相同hash。
- external recovery应与压力前GPU APC reference比较，同时保留cold hash作诊断。
- 跨connector使用统一`--workload-gpu-blocks`；旧矩阵全部撤销。
- 当前不跑性能矩阵、消融或context sweep，只做原生Linux长输出三级物理门禁。

## 修改

- `src/runtime/saver_bench.py`：vLLM CPU诊断模式、reference证据、统一workload预算。
- `src/integration/vllm/saver_workload.py`：核心恢复workload增加reference阶段。
- `experiments/run_pre_strategy_baseline.py`：公平性、失败门禁、动态max context、尾延迟和CV。
- `tests/test_saver/`：新增命令、workload、聚合回归测试。
- reproduction、实验指南、踩坑、旧报告撤销标记和本次审计报告。

## 本地验证与工件

- `python -m pytest tests/test_saver/test_saver_bench_model_args.py tests/test_saver/test_pre_strategy_baseline.py -q`
- 聚焦用例通过。
- 最终完整回归：`python -m pytest tests/test_saver -q`，248 passed；云端被测
  `c1ba67a`在提交后遥测补丁前为246 passed。
- 工件：`tmp/codex-wsl-out128-native-valid/`、`tmp/codex-wsl-out128-vllm-cpu-reference/`、
  `tmp/codex-wsl-out128-saver-reference/`。
- SAVER开发态结果：25/25，reference/recovery exact，external hit 128 tokens；目标未走SSD。

## 证据限制

WSL结果不是原生性能证据。旧pre-ljx矩阵的性能、消融、正确性和context结论均不可
引用。原生`c1ba67a`已完成246项单元测试和定向复验：

- vLLM CPU `prefix_reuse/out=128/CPU=4GiB`：8/8，reference/recovery均cached=128且exact。
- SAVER `tier_stress/out=128/SSD=2GiB`：18/18，10项物理门禁全通过；865 demote、
  8 promote/load、128 external tokens，SSD双向I/O非零。
- 相同SAVER配置使用1GiB SSD时目标在约1.14GB写入后被容量淘汰，门禁按预期失败。
- 云端工件：`tmp/recovery-audit-c1ba67a/`，manifest hash见长期审计报告。

## 下一步

数据层长输出三级正确性问题已关闭。下一步由ljx基于`docs/policy-contract.md`优化
策略；稳定后再按统一`--workload-gpu-blocks`协议重建正式基线和消融。当前不要复用
旧pre-ljx数值，也不要立即运行完整矩阵。
