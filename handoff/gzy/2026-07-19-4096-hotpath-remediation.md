# 2026-07-19 4096 数据热路径整改

## Scope与基线

- 起点：`56abe48`（telemetry schema v4）。
- 云端使用`/root/proj21-p1-56abe48` detached clean worktree；未修改
  `/root/proj21`的脏主工作树。
- 环境：RTX 4090 24 GiB、12 CPU quota、90 GiB cgroup RAM、XFS SSD、Qwen3-4B、
  PyTorch 2.11.0+cu130、vLLM 0.23.0。
- 原生完整单测：`391 passed in 16.53s`。

## 单点证据

16请求mixed diagnostic、4096 prompt、32 output、1 RPS、零显式warmup；先用5个native
cold请求校准真实重算成本，再只运行`saver-offload`一个点。trace SHA256：
`1c6024e76f518404affd2e64c28fd1e5a8799a38ba82ba856f3f9416e644aab9`。

- 16/16完成、零错误、trace integrity通过；point因SLO fraction 0.75和
  achieved/offered 0.8936失败，不能作为正式性能结论。
- mean/p95/p99 TTFT为576.5/1268.9/1374.5 ms；request throughput 0.8936 RPS，
  goodput 0.6702 RPS。learn/adapt各只有50%请求满足SLO。
- 物理CPU复用496 tokens；GPU→CPU保存224 blocks，SSD只写1 block，无SSD load/promotion。
  因此本点没有promotion/SSD读取争抢，也不是三级性能点。
- 35次store prefix共扫描4065个逻辑/物理block，只接纳224、拒绝3841；策略原始遥测约
  3.2 MiB。这个O(prefix长度)的完整feature+双JSON事件热路径是确定的结构性浪费。
- MLT旧总延迟起点晚于mapping prepare，造成总延迟小于分段时间；旧总延迟值失效。SSD
  store worker实际约7.2 ms，而2.19 s是scheduler迟到观测完成的生命周期，不是介质写耗时。

原始工件：

- trace：`tmp/p1-4096-telemetry-trace-20260719-56abe48/`
- run：`tmp/p1-4096-telemetry-run-20260719-56abe48/`

## 修复

- 内置adaptive引擎对超出owner probation窗口的确定性tail拒绝跳过完整snapshot/engine调用，
  仍创建相同逐key sticky拒绝并保留后续owner扩窗升级。
- 同reason/limit的拒绝压缩为带`decision_count`和范围的一条`policy_decision`；manager的
  admission也按结果批量记录。metrics和phase汇总按`decision_count`恢复原逻辑计数。
- 自定义policy engine明确禁用该快路径；KV group物理计数、逐key返回、backing和SSD行为不变。
- MLT任务总计时从handler接受任务开始，包含staging和mapping准备；不改变传输执行。
- 同trace复验确认正确总计时后，GPU→CPU/H2D平均总延迟为106/51 ms，其中slot mapping准备
  约77/26 ms。后续修复缓存静态KV geometry/`kv_ptrs`/slot offset，并把本job block ID和
  slot mapping改为transfer stream上的设备侧生成；pending仍持有全部临时tensor直到event完成。

## 验证与下一步

- 聚焦测试：policy/metrics/competition/MLT共`108 passed`；最终commit `19f684c`完整本地
  测试为`396 passed in 11.66s`，clean原生Linux为`396 passed in 22.78s`。

## 中断恢复后的定点复验

全部点复用同一trace SHA、模型、4096/128/32 token、0.40 GPU预算、0.25 GiB CPU、
4 GiB run-scoped SSD、16并发上限、1 RPS、1000/5000 ms SLO和单次确认。除P7外，
所有SAVER点的逻辑动作与物理结果均保持：save/load为224/31 blocks、external hit为496
tokens、SSD demote/promote为1/0。它们是CPU层复用诊断，不是三级性能点。

| 点 | commit/变化 | throughput/goodput RPS | mean/p95 TTFT ms | SLO | 关键定位 |
|---|---|---:|---:|---:|---|
| P1 | `56abe48` telemetry v4 | 0.8936/0.6702 | 576.5/1268.9 | 75% | 原始策略遥测约3.2 MiB；旧MLT总时延口径失效 |
| P2 | `779077a` tail批处理 | 0.8918/0.6688 | 577.1/1312.6 | 75% | 遥测降至424292 bytes，逻辑决策不变；MLT D2H/H2D为106.2/51.3 ms |
| P3 | `8ed865d`设备侧mapping | 0.8901/0.6676 | 564.0/1284.8 | 75% | H2D mapping降至0.228 ms、总时延24.5 ms；D2H mapping仍78.8 ms |
| P4 | `c5b6a31`锁页异步块索引 | 0.8945/0.6709 | 575.3/1277.5 | 75% | D2H/H2D mapping均约0.23 ms，但MLT总时延仍111.7/26.2 ms |
| P5 | `c5b6a31`、`mlt-mode=off` | 0.8934/0.6700 | 555.6/1250.7 | 75% | native D2H/H2D仅2.7/1.7 ms，证明MLT实现是独立严重短板 |
| P6 | `8e4f354`、`mlt-mode=auto` | 0.8910/0.6683 | 563.2/1286.2 | 75% | 启动比值1.565，明确`effective=native`；正确性与物理计数不变 |
| P7 | `8e4f354`、native/no-APC | 0.8818/0.6613 | 543.8/1289.8 | 75% | 同一trace、同一phase出现相同SLO失败，隔离出基础排队因素 |

P6与P7均16/16完成、零请求错误、trace integrity通过。cold_start/shift各100%满足SLO，
learn/adapt各50%；失败请求恰好落在trace约5.80-6.02 s和15.37-16.00 s的密集到达簇。
因此当前75%不是SAVER独有故障，也不能通过放宽门禁或修改trace“修好”。16请求、99%门槛
事实上要求零失败；后续应使用锁定的正式长trace和RPS搜索比较最大可持续goodput。

## 修复后的合同

- `auto`除能力和CUDA正确性外，必须通过与vLLM native的4-block、三次交替roundtrip中位数
  门禁；允许最大慢速比1.25。拒绝时记录requested/effective、ratio和原因。
- `on`保留强制MLT用于功能门禁和专项优化；慢于native不能包装成生产收益。
- block ID使用锁页host tensor异步上传，pending持有到event完成；D2H提交线程不再因pageable
  upload等待计算流。该修复消除了约78 ms的伪mapping阻塞，但不改变实际kernel成本。
- 本轮没有修改完整块、key、SSD事务、refcount、准入动作、external hit或benchmark SLO定义。
- `19f684c`把MLT性能资格详情加入聚合结果。使用该提交只读重放P6原始JSONL，得到
  `mlt_roundtrip_us=3982.673`、`native_roundtrip_us=2544.048`、ratio `1.5655`、阈值
  `1.25`和`performance_gate_passed=false`；未修改原始工件或历史point result。

## 工件与限制

云端detached clean worktree及manifest：

- P1：`/root/proj21-p1-56abe48/tmp/p1-4096-telemetry-run-20260719-56abe48/`，
  manifest SHA256 `1fcd9a72463b9c2efc8dd54b4ea15e5aa9db4852e044d9fb9014cb67bcca6d10`。
- P2：`/root/proj21-p2-779077a/tmp/p2-4096-telemetry-run-20260719-779077a/`，
  manifest SHA256 `687f153f31006c236c9bfb19ad4d62006a1d814da944b74a70fe9fc771f3f9db`。
- P3：`/root/proj21-p3-8ed865d/tmp/p3-4096-telemetry-run-20260719-8ed865d/`，
  manifest SHA256 `938a5058a2c4e724b8bf35d31c58f819a47ac6bcd16402581bae2848eeb1d3a0`。
- P4/P5：`/root/proj21-p4-c5b6a31/tmp/p4-4096-telemetry-run-20260719-c5b6a31/`与
  `p5-4096-native-copy-run-20260719-c5b6a31/`，manifest SHA256分别为
  `f935a960694ac498f73d825c0a831b1c958980947cf6720b89d073c9dab11d36`和
  `87ae33d07d87a30752e366d778460c66d2cf23929c62234e280207705470b34b`。
- P6/P7：`/root/proj21-p6-8e4f354/tmp/p6-4096-auto-gate-run-20260719-8e4f354/`与
  `p7-4096-native-baseline-20260722-8e4f354/`，manifest SHA256分别为
  `7a6fe5c936c7a9fa2dbc3290b6fc8876d0d1c3a5c3b807e4c087b444731c67d0`和
  `0db747d5e7b416f9683e7001428788de2c2e8183f03aa751534797136cb0c1c9`。

限制：全部性能数值均是16请求单次diagnostic，不能证明正式吞吐增幅、MLT收益或SAVER已
不弱于基线；P6没有SSD promotion。下一步不再调这个短trace，先完成正式长trace的配对RPS
边界；MLT kernel优化作为独立任务，验收标准是`on`保持exact且相对native门禁通过。
