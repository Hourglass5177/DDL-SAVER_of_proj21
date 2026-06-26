# 下一阶段队伍分工和任务清单

日期：2026-06-26

## 分工原则

归档的`archive/legacy/docs/collaboration/`中，原阶段3分工是：

- 高致远：系统接入、Connector、驱逐策略和真实系统实验。
- 李金轩：加载策略、加载/重算决策和消融实验。
- 沈茜琳：压缩/稀疏化调研、trace参数、实验表格和图表。

当前主线已从“先接LMCache再分策略”调整为“自有GPU/CPU/SSD三级存储系统+vLLMConnector”。因此保留成员能力分工，但任务落点改到当前`src/saver/`和`saver-v2`真实链路。

## 总目标

在比赛材料定稿前，交付一条可复现、可解释、有消融证据的SAVER三级存储系统：

1. 正确性：真实Qwen+vLLMsmoke exactmatch。
2. 性能：有默认v2矩阵和LMCache/vLLM基线对比。
3. 系统性：有SSD长压测、观测指标和开销报告。
4. 协作：每个人都有明确可提交产物，不互相阻塞。

## 成员任务

### 高致远：系统主线和真实链路

职责：保证`saver-v2`端到端正确，推进核心代码路径和真实benchmark。

任务：

1. 维护`SAVERConnectorV2`默认路径：directpacked保存 + `BatchedCppCopyAdapter`加载。
2. 修复并验证`multi_layer_kv_transfer`，但在独立round-trip和真实smoke通过前不默认启用。
3. 维护`src/runtime/saver_bench.py`，提供小矩阵和最终矩阵入口。
4. 整理第三方边界：vLLM、LMCache衍生代码、本队新增代码。
5. 负责最终系统架构图和核心代码讲解。

交付物：

- `tests/test_saver/`新增或更新multi-layer round-trip测试。
- `saver-v2`smoke记录。
- benchmark矩阵原始结果和汇总表。
- PPT中的系统架构、链路和贡献页面。

验收标准：

- `python -m pytest -q`通过。
- `saver-v2`smoke 12/12 exactmatch。
- 任何默认路径变更必须有测试和smoke证明。

### 李金轩：加载策略、SSD链路和消融实验

职责：把加载/迁移策略从“可用代码”推进到“可解释实验结果”。

任务：

1. 设计并实现load/store/SSD策略消融开关：gate off、FTRL off、SSD off、copy adapter切换。
2. 扩展SSD长压测：CPU容量压力、CPU到SSDdemote、SSD读取、catalog状态一致性。
3. 增加load-vs-recompute成本模型记录字段，用于解释何时加载、何时放弃命中。
4. 为`saver_analyse.py`补充消融表格和关键指标统计。
5. 和高致远对齐benchmark命令，保证同一批实验可复现。

交付物：

- SSD长压测脚本或`saver_ssd_gate.py`增强。
- 消融实验配置和结果表。
- 加载策略说明：输入信号、决策规则、失败回退。
- 系统开销报告中的SSD和load策略部分。

验收标准：

- SSD路径至少有一个可复现长压测结果。
- 消融实验能区分APC、LMCache、自有SAVER命中。
- 结果表包含TTFT、ITL、吞吐、hit tokens、loaded payload count、CPU/GPU/SSD资源指标。

### 沈茜琳：压缩方向、实验材料和展示

职责：把压缩/稀疏化方向变成可写入报告的调研和候选扩展，同时负责实验图表表达。

任务：

1. 调研KVCache compression、quantized KV、token dropping、稀疏化与LMCache/vLLM已有能力。
2. 判断哪些压缩方向适合当前SAVER数据面，哪些只能作为未来工作。
3. 设计实验图表模板：架构图、链路时序图、矩阵对比图、消融柱状图、系统开销表。
4. 整理`docs/ai-usage/README.md`和比赛披露材料，保持精简但符合要求。
5. 准备PPT和演示视频脚本初稿。

交付物：

- 压缩/稀疏化调研摘要。
- 图表模板和最终报告图。
- PPT初稿和演示脚本。
- 第三方对比和未来工作页面。

验收标准：

- 不把未接入真实系统的压缩方案写成已完成收益。
- 图表能复现到具体命令或结果文件。
- PPT明确区分vLLMAPC、LMCache和SAVER自有三级存储收益。

## 阶段时间线

### Phase A：正确性封板

负责人：高致远主导，李金轩协助。

任务：

1. 跑`python -m pytest -q`。
2. 跑`saver-v2`smoke。
3. 增加multi-layer CUDAround-trip测试。
4. 做catalog/payload/storage一致性检查。

退出条件：

- 默认路径测试和smoke全部通过。
- `multi_layer_kv_transfer`有明确结论：可默认、继续实验或放弃。

### Phase B：SSD和消融

负责人：李金轩主导，高致远协助。

任务：

1. SSD长压测。
2. 小矩阵benchmark。
3. gate/FTRL/SSD/copy adapter消融。
4. 结果统一导出到分析脚本可读格式。

退出条件：

- 至少有一张可写入报告的消融表。
- SSD路径有可解释的成功/失败记录。

### Phase C：报告和答辩材料

负责人：沈茜琳主导，三人共同校对。

任务：

1. 系统架构图。
2. 实验结果图表。
3. 第三方边界和贡献说明。
4. PPT和演示视频脚本。

退出条件：

- 每个性能结论都能追溯到命令、日志或结果文件。
- 每个“已完成”表述都有测试或smoke支撑。

## 每日协作规则

1. 开始前先`git status --short --branch`和`git pull --ff-only`。
2. 修改前确认是否在当前主线目录：`src/saver/`、`src/integration/vllm/`、`src/runtime/saver_bench.py`、`tests/test_saver/`、`docs/`。
3. 不修改vLLM源码。
4. 不提交`docs/handoff/`、`AGENTS.md`、`CLAUDE.md`、`.codex/`等本地接手文件。
5. commit message使用`feat:`、`fix:`、`test:`、`docs:`前缀。
6. 一个提交只做一个主题，实验结果和代码变更尽量分开。
7. 任何真实收益结论必须写清楚环境、命令、commit和指标。

## 当前任务看板

| 优先级 | 任务 | 负责人 | 状态 |
| --- | --- | --- | --- |
| P0 | 保持默认测试和v2smoke通过 | 高致远 | 进行中 |
| P0 | multi-layer CUDAround-trip测试 | 高致远 | 待做 |
| P1 | SSD长压测和状态一致性检查 | 李金轩 | 待做 |
| P1 | benchmark小矩阵和消融配置 | 李金轩 | 待做 |
| P1 | 实验图表模板 | 沈茜琳 | 待做 |
| P2 | 压缩/稀疏化调研摘要 | 沈茜琳 | 待做 |
| P2 | 系统开销报告 | 李金轩、沈茜琳 | 待做 |
| P2 | PPT和视频脚本 | 沈茜琳、高致远 | 待做 |

## 风险控制

- 如果`multi_layer_kv_transfer`继续exactmatch失败，则默认路径保持`BatchedCppCopyAdapter`，PPT只把multi-layer写成实验分支。
- 如果SSD长压测不稳定，则报告中只写CPU主路径和SSD代码路径验证，不写SSD收益。
- 如果benchmark矩阵时间不足，则优先保留baseline、SAVER默认、一个消融和一个系统开销表。
