# 恢复正确性与基准方法审计

> 日期：2026-07-15  
> 状态：本地修复与原生 Linux 定向复验已完成
> 审计起点：`4243fb9`

## 1. 范围与阅读记录

本次针对优化前基线暴露的长输出不一致、模式间性能差异、准入消融和上下文扩展
结论做端到端复核。行动前阅读了：

- `AGENTS.md`、`README.md`
- `docs/repository-layout.md`、`docs/design.md`、`docs/reproduction.md`
- `docs/contest/比赛摘要.md`、`docs/advanced_plan.md`
- `docs/progress/README.md`、`handoff/README.md`、`handoff/gzy/README.md`
- 最新原生门禁和优化前基线的 analysis/handoff
- `experiments/EXPERIMENT_GUIDE.md`、`experiments/BENCHMARK_PITFALLS.md`
- `saver_bench.py`、`saver_workload.py`、pre-strategy编排器、offloading主路径和相关测试
- 当前环境安装的vLLM 0.23 OffloadingConnector、CPU manager/handler和tier manager

## 2. 审计结论

### 2.1 `out=128`不是已证明的SAVER数据损坏

旧workload把冷态完整prefill输出直接与external recovery输出比较。恢复时vLLM命中
完整block并只重算开放tail，两者的attention kernel分段不同；微小数值差异可能在
长贪心解码后放大成文本分叉。

本地WSL同模型、seed和workload得到：

| 模式 | 冷态hash | 恢复hash | 旧比较 | 等价GPU reference→恢复 |
|---|---:|---:|---:|---:|
| pure native | `83343990aca2` | `83343990aca2` | exact | N/A，无缓存命中 |
| vLLM CPUOffloadingSpec | `83343990aca2` | `35c434347ec1` | false | `35c...`=`35c...`，exact |
| SAVER offload | `83343990aca2` | `35c434347ec1` | false | `35c...`=`35c...`，exact |

vLLM官方CPU offload与SAVER产生相同恢复hash和相同旧分歧位置，说明该现象属于共享
offloading/APC执行边界，不能定位为SAVER SSD、MLT、准入或payload损坏。加入压力前
GPU驻留reference后，SAVER的reference与恢复逐字一致，物理external hit为128 tokens。

### 2.2 旧正式矩阵不具备跨模式可比性

`saver_bench.py`原先按每个服务启动后探测的`num_gpu_blocks`计算filler。connector
占用不同导致SAVER/LMCache约84请求，而native/APC约152请求；TTFT、吞吐、CPU和
策略事件均来自不同请求集合。诸如“SAVER在ctx=4096比LMCache快21%”不能保留。

### 2.3 `no_admission`不能证明策略收益

旧`no_admission`运行虽更快，但`promote_count=0`、`external_hit_tokens=0`且SSD物理
读取为0。它通过重算绕过了外部恢复成本，不能用于说明准入阈值更优或更差。

### 2.4 旧context-extension结论无效

编排器固定`max_model_len=4608`，却请求6144--16384 context；高context的HTTP 400
首先违反runner配置，不是GPU容量或三级存储边界。原“全部1.0x”结论撤销。

### 2.5 统计实现与声明不一致

旧脚本声明CV大于10%扩展到5次，但只跑3次；解析了p95/p99却未聚合；只要存在
`single_result.json`就把非零退出或exact失败记为`ok`；功能门禁失败也不会阻止后续
矩阵。这些都会把失败样本混入性能结论。

## 3. 已完成修复

1. 三个核心恢复workload增加压力前GPU驻留`reference`阶段。
2. 结果同时记录cold/reference/recovery hash、reference来源和cached tokens。
3. 功能门禁新增`gpu_reference_cached_tokens>0`，避免参考请求实际重算。
4. 新增`vllm-cpu-offload`诊断模式，直接使用vLLM官方`CPUOffloadingSpec`。
5. 新增`--workload-gpu-blocks`，分开记录物理GPU blocks和统一压力预算。
6. pre-strategy矩阵缺少统一block预算时拒绝执行；功能门禁可把实际探测值传给后续。
7. context运行动态满足`max_model_len >= context + output + margin`。
8. 非零退出、请求错误或exact失败不再进入成功聚合。
9. p95/p99进入run-level聚合；CV超过10%时追加seed 44/45。
10. 功能门禁使用128-token长输出，失败立即停止后续性能和扩展阶段。

## 4. 本地验证

- 聚焦runner/workload/编排器测试：新增reference/cache/Git身份用例均通过。
- 最终完整`tests/test_saver`回归：248 passed。
- pure native `tier_stress/out=128`：53/53，冷态两次exact。
- vLLM CPU offload旧比较：25/25，冷态与恢复分叉；新GPU reference比较exact。
- SAVER新比较：25/25，GPU reference与恢复exact，GPU→CPU和CPU→GPU各8 blocks，
  external hit 128 tokens。该运行未从SSD恢复目标，只用于CPU恢复诊断。

本地工件位于`tmp/codex-wsl-out128-*`，工作树为dirty开发态，因此不作为原生Linux
正式证据，也不用于性能结论。

## 5. 原生Linux定向复验

环境为RTX 4090 24 GiB、约12个cgroup CPU、90 GiB有效内存、XFS SSD、
PyTorch 2.11.0+cu130、vLLM 0.23.0和Qwen3-4B。被测commit为`c1ba67a`，
SAVER结果`metrics_git_dirty=false`。完整单元测试为246 passed。

| 运行 | 结果 | 关键证据 |
|---|---|---|
| vLLM CPU tier_stress, CPU 0.25 GiB | 诊断失败，未恢复 | reference cached=128；recovery回到cold hash，目标已从CPU淘汰 |
| vLLM CPU prefix_reuse, CPU 4 GiB | 通过 | 8/8请求；reference/recovery均cached=128；`fd1e9df0ca4d`逐字一致 |
| SAVER tier_stress, SSD 1 GiB | 门禁失败 | 写约1.14 GB后目标被容量淘汰；promote/load/external/SSD read均为0 |
| SAVER tier_stress, SSD 2 GiB | 全部10项通过 | 18/18；865 demote、8 promote/load、128 external tokens；SSD读18,874,368、写2,040,791,040 bytes |

SAVER通过运行的cold hash为`f5db09af5d86`，GPU reference和SSD recovery均为
`fd1e9df0ca4d`。`auto`实际记录MLT D2H 865 blocks、H2D 8 blocks且无fallback；
本轮只请求`require-offload-roundtrip`，因此它补强功能事实，但不替代已有的
`require-mlt-roundtrip`严格证据，也不构成MLT性能收益。

原始工件位于云端`tmp/recovery-audit-c1ba67a/`。manifest文件自身SHA256：

- SAVER 2 GiB通过：`9bf0c4a2dfacfd00d08db24dba0ecfca67ed0d33dc25a0978127eb286268ce00`
- SAVER 1 GiB失败：`81513613c5d8966b412b822501c9e45778e34e84a03489c669a02392243299c2`
- vLLM CPU prefix通过：`975a24f829a6336878d46eb094234a3bca1459c334a1ddfddbd887c3920aa8b9`
- vLLM CPU tier失败：`47b0baf2df350c697700e2f2a7f5c55e7a9df22595fbf974649937f337d154a8`

## 6. 仍未解决和后续顺序

- 旧性能矩阵、策略消融和context sweep全部需要在统一workload协议下重做，但应等
  ljx策略改进和系统稳定后执行，当前不消耗云资源。
- 多模型、多GPU、TP/PP、多KV group仍未验证。
- ENOSPC/cancel/crash等故障注入范围不因本次修改而扩大。
- SSD容量不是跨模型常量；本次1/2 GiB结果只说明该Qwen3-4B长输出门禁的工作集，
  后续必须按实际写入量和目标存活校准，不能把2 GiB硬编码为所有环境事实。
- GPU reference与冷态不同属于可解释的数值路径差异；若比赛要求bitwise对齐冷态
  prefill，需要另设logit/KV字节级诊断，不能通过放宽exact门禁掩盖。
