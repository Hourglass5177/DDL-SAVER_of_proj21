# 原生 Linux 仓库收尾资格记录

日期：2026-07-24

## 1. 范围与结论

本记录只验证提交`f5c3ea7d773dd5bdf40cd13fa67dc63a7ecf389d`的本地完整回归、
新增SSD故障合同和MLT三模式分类。它不是性能矩阵、goodput、容量边界或比赛收益结论。

当前结论：

1. 本地与原生Linux完整单元回归均为`667 passed`。
2. 原生`short-write`和`queue-saturation`服务级故障门禁通过。
3. 本次MLT `off/auto/on`运行均完成请求且输出exact，但都没有形成SSD读取/提升，严格
   roundtrip门禁因此失败；MLT最终候选资格仍未关闭。
4. `auto`测得MLT/native启动roundtrip比值`1.512`，高于`1.25`阈值，正确选择
   `effective=native`；`on`只证明本次D2H使用MLT，没有H2D证据。
5. C8继续为No-Go，最终性能矩阵保持冻结。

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

三次运行使用相同Qwen3-4B、context 2048、`max_model_len=4608`、GPU利用率0.40、
CPU池0.25 GiB、BF16逻辑KV、eager/all/diagnostic。为控制剩余磁盘占用，本次SSD池临时
设为1 GiB；`off`请求普通三级门禁，`auto/on`请求严格MLT双向门禁。
每个run的精确argv、环境和服务身份保存在各自`command.json`、`environment.json`和
`single_result.json.config`；外层退出码保存在`exit-codes.txt`。

| mode | effective | exact | demote/promote | external tokens | 结论 |
|---|---|---:|---:|---:|---|
| off | native | true | 589 / 0 | 0 | 无SSD read/H2D，普通三级门禁失败 |
| auto | native | true | 596 / 0 | 0 | 性能门禁比值1.512，正确回退；同时无SSD read/H2D |
| on | mlt | true | 585 / 0 | 0 | D2H 585 blocks使用MLT，但无SSD read/H2D，严格门禁失败 |

三次GPU reference均真实APC命中128 tokens，recovery输出与reference exact，但recovery的
APC cached tokens为0；最终结果来自重算，不能记作SAVER external hit。三个run都记录非零
SSD write和零SSD read。

这一现象在`off/auto/on`三种传输模式共同出现，而同提交、2 GiB SSD的两个故障门禁可形成
真实promotion，因此现有证据不足以把失败归因于MLT或payload错误。较可能的解释是1 GiB
SSD与15个filler组成的工作集没有保留目标prefix，但尚未完成事件级确认，不能写成既定根因。

工件：

```text
/root/autodl-tmp/proj21-evidence/native-closeout-f5c3ea7-mlt-20260724/
off manifest：11行，SHA256 5b06184a68d6904d6a7bf971d8ca78d1b664f77e4785ad1924f55520b0093e38
auto manifest：11行，SHA256 d5952d119a34a6ebc4cd732f9192030e5b53d445115eee1ef78b999bc4ded510
on manifest：11行，SHA256 950448211b1f3b65509b084b0cf2950f2d47b65c11f618de050c86c4fe369b0a
```

## 6. 明日恢复顺序

1. 不重跑已通过的单元测试和两个故障case。
2. 只读检查三次MLT工件中目标prefix的store、resident、eviction、lookup和SSD容量事件，
   确认是容量覆盖、workload校准还是lookup状态问题。
3. 修正前提后只运行一个`off`三级校准点；必须先取得SSD read/promotion/external hit。
4. `off`通过后，才以完全相同工作集各运行一次`auto`和`on`完成分类。
5. 根据结果关闭或继续C7；在C7完成和C8书面Go之前，不运行最终矩阵。
