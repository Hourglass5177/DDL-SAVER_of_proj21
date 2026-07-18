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

- 聚焦测试：policy/metrics/competition/MLT共`108 passed`；完整本地测试`395 passed in 15.48s`。
- 仍需在新clean commit上复跑同一云端单点，比较原始telemetry字节、
  SLO、TTFT、传输分段和逻辑决策计数。只允许以相同trace/config比较；单次改善仍不是正式收益。
