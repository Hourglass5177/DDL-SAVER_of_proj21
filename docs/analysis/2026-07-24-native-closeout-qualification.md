# 原生 Linux 仓库收尾资格记录

日期：2026-07-24

## 1. 范围与结论

本记录只验证提交`f5c3ea7d773dd5bdf40cd13fa67dc63a7ecf389d`的本地完整回归、
新增SSD故障合同和MLT三模式分类。它不是性能矩阵、goodput、容量边界或比赛收益结论。

当前结论：

1. 本地与原生Linux完整单元回归均为`667 passed`。
2. 原生`short-write`和`queue-saturation`服务级故障门禁通过。
3. 事件复核确认首次1 GiB三模式失败来自目标key被容量LRU淘汰；2 GiB固定工作集下，
   `off`完成native-copy同key三级roundtrip，`on`完成MLT双向同key三级roundtrip。
4. `auto`测得MLT/native启动roundtrip比值`1.527`，高于`1.25`阈值，正确选择
   `effective=native`；其strict运行按定义不是MLT正例。
5. C7功能资格已经关闭；当前候选缺少C6要求的2048/4096结构性性能定点，因此C8性能测试
   准入仍为No-Go，最终矩阵保持冻结。

## 2. 仓库与环境

- 本地与`origin/gzy`提交：`f5c3ea7d773dd5bdf40cd13fa67dc63a7ecf389d`。
- 云端原工作树`/root/proj21`存在10个未提交源码/测试修改，并落后远端37个提交；未对其
  执行pull、reset、stash、删除或覆盖。
- 原生验证使用detached clean worktree：
  `/root/proj21-closeout-f5c3ea7`。
- 主机：`autodl-container-8d194cb26f-2229396f`，kernel 5.15.0-89-generic。
- GPU：NVIDIA GeForce RTX 4090，UUID
  `GPU-b6d2349f-aa7a-2304-cf05-b4c9b470e2c9`，24,564 MiB，driver 595.58.03。
- CPU：Intel Xeon Platinum 8352V；cgroup配额12核；cgroup有效内存90 GiB。
- SSD：`/dev/md127`上的XFS，50 GiB，运行前约11 GiB可用。
- Python 3.12.13，PyTorch 2.11.0+cu130，CUDA runtime 13.0，
  vLLM 0.23.0，LMCache 0.4.7。
- 模型：Qwen3-4B，本地revision
  `1cfa9a7208912126459214e8b04321603b3df60c`。

本地`AGENTS.md`/`CLAUDE.md`通过SSH直接同步到云端两个工作树，SHA256均为
`08256ee50d28466ba1bb8f4c7f497281f4781af05a404239a1a92e82798c68c6`；
它们保持Git忽略，未进入提交。

## 3. 回归

```text
WSL tests/test_saver：667 passed in 17.24s
原生 Linux tests/test_saver：667 passed in 30.18s
module boundaries：passed
repository hygiene：passed
compileall：passed
git diff --check：passed
独立auditor最后一项事务回滚复验：3 passed
```

第一次原生pytest的SSH流式输出被截断，未据此下结论；第二次把输出写入
`tmp/closeout-f5c3ea7/unit-tests.log`后读取完整末尾，确认上述结果。同一测试未继续重跑。

## 4. SSD故障门禁

统一配置为单卡Qwen3-4B、context 2048、`max_model_len=4608`、GPU利用率0.40、
CPU池0.25 GiB、SSD池2 GiB、MLT off、eager/all/diagnostic和
`--require-offload-roundtrip`。只选择新增的`short-write,queue-saturation`两个case。
精确外层命令、每个case最终argv和环境分别保存在工件根的driver log、
`native_data_gates.json`中各case的`command`字段及子目录`command.json`，没有用事后
手写参数替换原始记录。

| case | 结果 | exact | demote/promote | external tokens | SSD写/读 | 故障归属 |
|---|---|---:|---:|---:|---:|---|
| short-write | passed | true | 488 / 1 | 16 | 1,151,336,448 / 2,359,296 B | 1个真实partial short-write key；失败前未发布；另1个key完成三级链 |
| queue-saturation | passed | true | 402 / 8 | 128 | 948,436,992 / 18,874,368 B | 86个write_backpressure/resource-skipped key；CPU父任务和读取继续 |

两项均为clean commit、零请求错误、run identity一致、物理事件和失败key集合门禁通过，
且`performance_claim_eligible=false`。

工件：

```text
/root/autodl-tmp/proj21-evidence/native-closeout-f5c3ea7-faults-20260724/
MANIFEST.sha256：930行
manifest文件SHA256：
30590909c8827ec78d09269a15d0f8ef1b71adcf4866db40a541d14e1a3e4fbb
```

## 5. MLT三模式分类

### 5.1 首次1 GiB运行及事件级根因

首次三次运行使用相同Qwen3-4B、context 2048、`max_model_len=4608`、GPU利用率0.40、
CPU池0.25 GiB、BF16逻辑KV、eager/all/diagnostic，SSD池临时设为1 GiB。`off`请求普通
三级门禁，`auto/on`请求严格MLT双向门禁。

| mode | effective | exact | demote/promote | external tokens | 结论 |
|---|---|---:|---:|---:|---|
| off | native | true | 589 / 0 | 0 | 无SSD read/H2D，普通三级门禁失败 |
| auto | native | true | 596 / 0 | 0 | 性能门禁比值1.512，正确回退；同时无SSD read/H2D |
| on | mlt | true | 585 / 0 | 0 | D2H 585 blocks使用MLT，但无SSD read/H2D，严格门禁失败 |

事件级复核已经确认根因，不再只是容量猜测：

- 每个Qwen3-4B BF16逻辑块的物理记录为2,359,356 bytes，1 GiB池只能容纳455块。
- 三个run的成功store数分别为589、596、585，最终resident均为455。
- 每个run的8个目标key都先成功发布，随后在recovery lookup前全部出现
  `ssd_evict_complete`；恢复时8个key在CPU primary和SSD catalog都不存在。
- 因此manager没有进入promotion reserve、SSD load或H2D，recovery通过重算获得exact输出。
  这排除了MLT、key、namespace、payload和promotion状态机作为三次共同失败的根因。

首次工件继续保留为失败证据：

```text
/root/autodl-tmp/proj21-evidence/native-closeout-f5c3ea7-mlt-20260724/
off manifest：11行，SHA256 5b06184a68d6904d6a7bf971d8ca78d1b664f77e4785ad1924f55520b0093e38
auto manifest：11行，SHA256 d5952d119a34a6ebc4cd732f9192030e5b53d445115eee1ef78b999bc4ded510
on manifest：11行，SHA256 950448211b1f3b65509b084b0cf2950f2d47b65c11f618de050c86c4fe369b0a
```

### 5.2 2 GiB校准复验

复验固定`workload_gpu_blocks=727`和15个filler，只把SSD逻辑容量提高到2 GiB。结果如下：

| run | effective | exact | demote/promote | external | 严格门禁 |
|---|---|---:|---:|---:|---|
| off | native | true | 895 / 8 | 128 tokens | offload roundtrip通过 |
| auto | native | true | 988 / 0 | 0 | MLT strict失败，启动比值1.527触发正确fallback |
| on（根盘） | mlt | true | 481 / 8 | 128 tokens | 两批store因物理ENOSPC失败，工件保留但不算通过 |
| on（XFS重跑） | mlt | true | 581 / 8 | 128 tokens | MLT roundtrip全部predicate通过 |

`off`的15个普通三级predicate全部通过：GPU reference真实APC命中、同key
`ssd_store_complete -> ssd_load_complete -> promotion_gpu_load_completed`为8块、
SSD读18,874,368 bytes、写2,111,569,920 bytes，零请求/事件失败且输出exact。

`auto`测得MLT/native启动比值1.527，高于1.25阈值，因此按设计选择native。它不可能同时
满足`mlt_effective=mlt`的strict predicate；本次2 GiB池还被988个store覆盖，故该run只用于
确认默认fallback分类，不作为三级恢复资格。普通native三级恢复已经由完全相同工作集的
`off`正例证明。

第一次`on`已经完成MLT D2H/H2D和同key三级恢复，但云端30 GiB overlay被此前六个run的
临时SSD payload占满，只剩88 KiB，导致两批store报告物理`ENOSPC`。这不是SAVER逻辑容量
或MLT错误。保留metrics、command、environment和日志后，只清理可再生的临时SSD payload，
并把SSD root显式放到仍有8.3 GiB可用空间的XFS工件盘重跑。

XFS重跑的20个MLT strict predicate全部通过：`effective=mlt`，MLT D2H 581块、H2D 8块，
同key三级链8块，SSD读18,874,368 bytes、写1,370,750,976 bytes，external hit 128 tokens，
无event failure、commit/dirty/run identity一致且输出exact。

校准工件：

```text
/root/autodl-tmp/proj21-evidence/native-closeout-f5c3ea7-mlt-calibrated-r2/
MANIFEST.sha256：44个文件
manifest文件SHA256：
57a5a6d04fa3a01432f306b4da35598f079374ed6e28813a53fcc02c76a59a43

/root/autodl-tmp/proj21-evidence/native-closeout-f5c3ea7-mlt-runtime-metadata-20260724/
MANIFEST.sha256：48个文件
manifest文件SHA256：
4b8cdd1286602fa4dff634dd7b15c7dcd8e455361adc679593285fc603002c57
```

## 6. C7结论

当前代码候选`f5c3ea7`的C7资格可以关闭：

1. clean原生完整单测为667 passed。
2. short-write与queue-saturation原生故障门禁通过。
3. `mlt-mode=off`完成native-copy同key三级roundtrip。
4. `mlt-mode=on`完成MLT双向同key三级roundtrip。
5. `mlt-mode=auto`因当前环境实测显著慢于native而正确选择fallback；这证明默认安全选择，
   不证明MLT性能收益。

以上均是单卡Qwen3-4B功能资格，不是正式性能、多模型、多拓扑或容量结论。原生运行严格
绑定`f5c3ea7`；后续docs-only提交没有自动继承新的运行身份。

## 7. C8书面Go/No-Go

结论为**功能资格Go、性能测试准入No-Go**：

- 主数据面正确性、失败语义、资源边界、模块边界、codec和策略接口已通过本轮功能资格。
- 当前默认`auto`不会启用已知慢于native的MLT；强制`on`只用于专项功能或优化实验。
- 四项比赛指标与系统开销已有直接scorecard合同；历史connectivity点和跨数值路径digest
  只保留为资格/边界诊断，不能进入性能结论。
- 真实crash/NVMe长压、多模型、多KV group、多GPU/TP/PP仍为明确未验证能力，不冒充基础
  单卡数据面阻塞项。
- 当前候选尚未完成执行计划C6要求的2048与4096结构性定点，无法证明代表性负载没有
  未解释的数量级退化，也无法据此确认正式性能测量已就绪。

下一步只能各运行一个高信息量2048/4096定点，记录绝对延迟、物理I/O、external hit和资源
开销，并按同缓存边界解释退化。出现未解释结构性短板时回到源码整改；两点闭合并更新书面
评审前，最终性能、goodput、容量和消融继续冻结。
