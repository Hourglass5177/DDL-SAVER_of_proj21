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
5. C7功能资格和C6短定点已经关闭；后续暴露的promotion固定30秒stall也已通过同trace
   原生复验闭合。正式性能准入仍因有效策略压力场景和正式重复配对未完成而保持No-Go。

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

## 7. C6结构性定点与C8书面决策

提交`4b712c1`修复了正式trace策略事件归属：只接受外部request ID完全相等或锚定vLLM
completion envelope，重复/空ID、二义性、跨run记录和malformed JSONL均fail-closed。
原生2048点确认该修复生效，但也暴露锁定Poisson trace与`max_concurrency=1`不兼容：
0.5 RPS下SAVER/native最大dispatch lag仍为1479/2167 ms。锁定trace最小间隔缩放到
0.25 RPS也只有82.1 ms，而单请求E2E约1 s，因此没有继续盲目降速。

代码复核确认replay先等待planned arrival再等待有界semaphore，dispatch lag包含客户端
排队；精确回放门禁不要求单并发。补充聚焦回归后，以同一v1 trace、0.5 RPS、
`max_concurrency=4`和不变的250 ms门禁各运行一个2048/4096 diagnostic：

| context | mode | passed | dispatch lag | TTFT mean/p95 | E2E mean/p95 | throughput | physical external hit |
|---|---|---:|---:|---:|---:|---:|---:|
| 2048 | SAVER | true | 3.02 ms | 174.7 / 239.8 ms | 1109 / 1249 ms | 0.4846 req/s | 80 CPU tokens |
| 2048 | native | true | 3.39 ms | 174.3 / 227.5 ms | 1066 / 1208 ms | 0.4840 req/s | N/A |
| 4096 | SAVER | true | 5.03 ms | 473.5 / 1038.9 ms | 1319 / 1921 ms | 0.4717 req/s | 608 CPU tokens |
| 4096 | native | true | 3.27 ms | 457.1 / 937.0 ms | 1321 / 2046 ms | 0.4702 req/s | N/A |

两点均为16/16完成，trace/request/response identity、输入输出长度、策略请求归属、资源采样
和正确commit通过。2048基本持平；4096 TTFT mean约高3.6%，p95约高10.9%，但E2E和吞吐
持平。该尾延迟是后续可信配对必须跟踪的风险；单次16请求、CPU-only恢复的diagnostic不足
以判定结构性退化，也不要求在没有复现前返回数据面调参。

两点完成后曾将C8更新为条件Go，只允许一次锁定v2 low-pressure connectivity。该点在
当前提交上完成480/480请求并形成SSD三级链，但暴露了新的结构性阻塞：

- 7264个physical external-hit tokens，SSD demote/promote为300/376，正确性和身份通过；
- promotion实际SSD load p99约135 ms，CPU→GPU p99约10.9 ms；
- promotion reservation queue p95却为30.004 s，13个请求等待约30 s后才
  `queue_stall_fallback`；
- learn/shift/recall TTFT p95约29.3/29.3/25.7 s，最大dispatch lag 8.34 s；
- wait reason为`cpu_allocation_unavailable` 67次、`owner_limit` 29次。

因此最终结论恢复为**功能资格Go、C8性能测试准入No-Go**：

- 主数据面正确性、失败语义、资源边界、模块边界、codec和策略接口已通过本轮功能资格。
- 当前默认`auto`不会启用已知慢于native的MLT；强制`on`只用于专项功能或优化实验。
- 四项比赛指标与系统开销已有直接scorecard合同；历史connectivity点和跨数值路径digest
  只保留为资格/边界诊断，不能进入性能结论。
- 真实crash/NVMe长压、多模型、多KV group、多GPU/TP/PP仍为明确未验证能力，不冒充基础
  单卡数据面阻塞项。
- C6的2048/4096短定点已经闭合，但v2长trace证明promotion竞争路径仍有固定30秒结构性
  stall；必须先修复为基于实际观测成本和竞争数的有界fail-open。
- 正式goodput、容量边界、四模式矩阵、消融和比赛性能结论继续冻结。

C6工件位于
`/root/autodl-tmp/proj21-evidence/c6-structural-4b712c1-20260724/`，111个文件的manifest
SHA256为`c63af55266f9c42a64e72ff06ca7d0c8174606456736235ff7148c0aae0ca59d`。
失败v2工件位于
`/root/autodl-tmp/proj21-evidence/c8-conditional-4b712c1-20260724/v2-connectivity/`；
内层manifest SHA256为
`5c2490bdcc37b990e6934ba5a40a86e99b96eda7a8efec1d4df8f01595f9187b`。它是状态机修复的
回归输入，不是性能结论。

## 8. Promotion修复候选

当前候选没有把30秒常量简单调小，而是拆分了两种生命周期：

- reserve前：稳定wait state、严格FIFO、真实重算/load成本与竞争波次共同决定不可续期的
  绝对等待预算；缺成本、无收益、预算耗尽或waiter超限均立即fail-open；
- reserve后：原`promotion_stall_timeout_s`仅作为active-I/O无进展硬watchdog，保持
  shared-flight consumer、CPU slot和临时pin的既有释放顺序。

load策略在同一请求的一次queue residence内只决定一次，避免scheduler重试污染在线策略
事件；终态telemetry按请求去重，并区分reserve前与I/O阶段fallback。runner、正式编排器和
原生门禁均显式透传并记录queue hard timeout、安全因子和waiter上限。before-I/O
fail-open保留的连续完整CPU前缀使用正式临时read pin，避免`lookup → prepare_load`
淘汰窗口，并将长prefix查找收敛为线性总成本。当前本地完整
`tests/test_saver`为713项通过，module boundary、repository hygiene、compileall和
`git diff --check`通过。以上是结构修复形成时的历史状态：当时只证明局部合同，尚未证明
原生v2尾延迟已经消失；后续最小原生复验结果见下一节。

## 9. Promotion原生复验

提交`7b2dcd3`包含`a30b155`的结构修复，并在同一锁定v2 low-pressure trace、相同资源和
压力配置上完成原生Linux复验。结果为480/480请求、零错误、exact arrival通过，最大
dispatch lag为2.392 ms；promotion queue mean/p95/p99/max为
0.732/1.198/1.901/1.996 ms。物理demote/promote为342/561，external-hit为9680 tokens，
SSD→GPU completed为8976 tokens，SSD load 605次且零错误。

57次plan reservation全部释放，reserve后I/O stall fallback为0；3次reserve前
`resource_wait_cost_unavailable`按合同及时fail-open。全部phase TTFT p95低于231 ms。
因此旧同trace的约30.004秒queue p95和13次固定30秒fallback已消失，且不是通过关闭SSD、
消除外部命中或放宽250 ms arrival门禁取得通过。

原生复验将“promotion固定30秒等待”从C8阻塞项中关闭。该结论仍只覆盖当前单GPU、
单模型和本次资源合同，不证明正式goodput、容量、多拓扑或策略收益。

## 10. 在线策略/LRU受控配对

提交`c0c57ce`新增`--saver-policy-pair`，在同一SAVER数据面上分别运行在线策略和
`policy_mode=lru`。runner要求锁定v2 low-pressure trace、相同clean commit、相同资源、
到达过程、SLO和除策略selector外一致的命令合同，并显式标记
`performance_claim_eligible=false`。

原生两点均为480/480、零错误、SLO成功率1.0、exact arrival和请求身份通过。两者
demote/promote均为342/561，external-hit均为9680 tokens，SSD→GPU completed均为
8976 tokens。在线策略产生281次Ghost命中和281次在线权重更新，LRU为0，证明学习链活动；
但两者物理结果相同，goodput约0.999 req/s且没有策略收益。在线策略的CPU和迁移开销略高。

因此当前结论是：配对执行与证据合同通过，但低压力同构trace没有制造可解释的淘汰选择
分叉，不能支持“在线策略优于LRU”。C8的30秒错误已关闭，正式性能准入仍因有效策略压力
场景和正式重复配对未完成而保持No-Go。完整工件、数值和下一步见
`docs/analysis/2026-07-24-promotion-native-and-policy-pair.md`。
