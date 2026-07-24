# 2026-07-24 仓库收尾交接

## Scope

- 分支：`gzy`
- 起始提交：`e46527a`
- promotion修复提交：`a30b155428d9459b7079d3c581e7cb80f4db13ae`
- 当前计划：
  `docs/analysis/2026-07-24-repository-closeout-execution-plan.md`
- 状态：C6短定点/C7功能资格闭合；promotion有界fail-open候选已完成本地实现和713项
  回归，等待最小原生复验。C8保持No-Go，最终性能矩阵、正式goodput、容量边界和完整消融
  冻结

## 已确认事实

1. P0、P1和P5已在既定范围完成。
2. P6已有clean原生expected-fault、shared-flight、partial-prefix和低压力v2 trace连通性证据，
   但不证明性能、容量、goodput或策略收益。
3. AST级依赖边界已落地；native gate的公共解析和fault判定已拆分，其他巨型runner只在
   能保持字节/CLI/monkeypatch合同的情况下继续拆。
4. short-write和queue saturation已有service-safe hook；真实crash/reconciliation仍为
   `unsupported/N/A`。
5. IdentityCodec已进入SSD namespace/header/checksum/load staging合同；在线压缩仍由后续
   codec实现承担。旧connector/runtime/storage/payload数据面已整体退休。
6. connectivity记录的总体SLO为0.94583、shift为0.8125、recall为0.91667；一组跨数值路径
   digest差异没有同缓存边界证明，不能归因SAVER payload。

## 已完成且禁止重复

1. 现有MLT工件已经完成目标key事件复核，不再重复根因调查。
2. `off`校准点和`on` XFS严格点已经通过，不重跑。
3. `auto`已经完成启动性能分类，比值1.527触发预期native fallback，不为取得strict通过而
   放宽门禁或强迫默认启用MLT。
4. 本地/原生667项、short-write和queue-saturation已有同候选证据，不重复执行。

## 2048结构性诊断与runner修复

首次2048诊断复用了既有16请求锁定v1 trace，trace SHA256为
`b4f710b9577228d0fd56c3db7a494061c49922b72bd78cd9279fb993b3cd6b06`，仅运行
`saver-offload`和显式关闭APC的`native`，没有启动4096或最终矩阵。两点均因客户端排队
导致dispatch lag超过250 ms而被exact replay证据拒绝；SAVER还因策略动作事件无法按请求
归属而失败。因此这次运行不构成性能结论。

事件级复核发现trace外部ID为`trace-00000`，vLLM策略事件ID为
`cmpl-trace-00000-0-<8位hex>`；旧聚合器错误地根据manifest SHA构造另一个前缀，导致真实
事件全部落入aggregate-only。修复后的聚合器只接受外部ID完全相等、锚定
`cmpl-<外部ID>`或锚定`cmpl-<外部ID>-0-<8位hex>`，拒绝子串、非规范后缀和二义性；
空/重复trace ID整段fail-closed，并单独统计direct/envelope/unmatched/ambiguous和跨run
事件。该修改只修复证据归属，不改变策略决策或数据面。

请求归属与replay调度回归补齐后，本地完整`tests/test_saver`为`679 passed`；compileall、
模块边界、repository hygiene和`git diff --check`同时通过。这里的679是新工作树证据，
原生Linux 667项仍绑定`f5c3ea7`，二者不得混写。

首次诊断工件：
`/root/autodl-tmp/proj21-evidence/c6-structural-f5c3ea7-20260724/ctx2048`。随后先以
0.5 RPS、`max_concurrency=1`和不变的250 ms门禁复验同一2048 diagnostic；它仍不能冒充
v2 connectivity或正式性能点。

提交`4b712c1`的0.5 RPS原生复验确认请求归属修复生效：268个事件归入四个phase，
1739个加权策略动作可按请求归属，全部使用锚定vLLM completion envelope，跨run事件为0；
SAVER有80个物理external-hit tokens。SAVER与native均为16/16完成、trace/request/response
identity和长度完整，但最大dispatch lag分别为1479 ms与2167 ms，超过未放宽的250 ms
门禁，因此两点都无效。

这不是单纯继续降到0.25 RPS就能修复的问题。锁定trace在1 RPS下最小相邻到达间隔只有
20.5 ms，缩放到0.25 RPS也只有82.1 ms；本轮单请求E2E p99分别约1046 ms和1159 ms。
`max_concurrency=1`会在Poisson burst处形成客户端排队。为避免无信息重跑，已停止4096，
只读代码复核确认replay先等待planned arrival、再等待并发semaphore，dispatch lag包含
semaphore排队；精确回放门禁校验scaled offsets但不要求单并发。因此选用同一v1 trace、
0.5 RPS和有界`max_concurrency=4`复验是合法diagnostic：它不改变trace内容或250 ms门禁，
也不能冒充已锁定的v2 connectivity。无需为此重新物化trace。

复验工件：
`/root/autodl-tmp/proj21-evidence/c6-structural-4b712c1-20260724/`，manifest 37文件，
SHA256 `7a1448727a5e1d38b667592e50b6ee072ae2863e97343afba8c9936a490686bf`。

补充调度回归后，以同一v1 trace、0.5 RPS、`max_concurrency=4`和250 ms门禁完成有效的
2048/4096 diagnostic：

| context | mode | dispatch lag | TTFT mean/p95 | E2E mean/p95 | throughput | physical external hit |
|---|---|---:|---:|---:|---:|---:|
| 2048 | SAVER | 3.02 ms | 174.7 / 239.8 ms | 1109 / 1249 ms | 0.4846 | 80 CPU tokens |
| 2048 | native | 3.39 ms | 174.3 / 227.5 ms | 1066 / 1208 ms | 0.4840 | N/A |
| 4096 | SAVER | 5.03 ms | 473.5 / 1038.9 ms | 1319 / 1921 ms | 0.4717 | 608 CPU tokens |
| 4096 | native | 3.27 ms | 457.1 / 937.0 ms | 1321 / 2046 ms | 0.4702 | N/A |

全部点16/16完成，trace/request/response identity、长度、策略归属、资源采样和commit门禁
通过。2048基本持平；4096 TTFT mean约高3.6%、p95约高10.9%，但E2E和吞吐持平。后者是
必须在可信配对中跟踪的尾延迟风险，不是单次16请求diagnostic已经证明的结构性缺陷。
C6工件加入有效点后共111个文件，最终manifest SHA256为
`c63af55266f9c42a64e72ff06ca7d0c8174606456736235ff7148c0aae0ca59d`。

## 本轮已实施

- 新增`docs/lmcache-integration-boundary.md`，固定选择性复用与自主状态机边界。
- 新增`scripts/check_module_boundaries.py`和合成违规测试。
- `experiments/run_native_data_gates.py`的纯解析及fault合同迁入
  `experiments/native_gates/`，原导入路径保持。
- 新增`src/integration/vllm/offloading/codec.py`；identity-v1进入新对象header和namespace。
  decoder保留identity-v0格式诊断能力，但namespace升级安全失效旧root，禁止v0/v1混写。
- 删除旧connector、payload store、catalog/movement、旧storage manager及其专属测试；
  `saver-v2-legacy`不再是CLI入口。
- SSD新增`short_write_after_partial`和`queue_saturation`诊断hook；前者产生正字节部分写后
  清理且不发布，后者回压跳过不发布resident、physical store或external hit。
- SSD执行器改为全局load优先并采用有界read burst，避免前台promotion排在后台write后，
  也避免write永久饥饿。
- request在`on_new_request`即登记活跃；后台非紧急SSD写不会与尚未形成完整block的前台
  请求竞争；初始化异常共同回滚本次新增的活跃owner和recompute profile，同时保留进入
  回调前已有的同ID状态。
- policy成本改用`total_worker_us`，scheduler迟轮询仍只保留为用户可见生命周期指标。
- adaptive sticky tail只完整评估新owner扩展的probation窗口。
- deferred backing验证预期KV group集合并按逻辑block原子提交；CPU高压episode的非紧急
  SSD写具有不退款credit，SSD满载无净收益时停止轮换。
- 模块边界同时禁止主数据面/正式runner隐式导入离线压缩；旧`.pt` payload扫描和两个
  legacy伪指标已从当前runner与报告schema删除。

## 已验证

```text
合并收尾聚焦批次（审计前）：346 passed
审计修复聚焦批次：363 passed
request/profile rollback聚焦批次：69 passed
python -m pytest tests/test_saver -q：667 passed
python scripts/check_module_boundaries.py：passed
python scripts/check_repository_hygiene.py：passed
python -m compileall -q src experiments scripts tests/test_saver：passed
git diff --check：passed
```

以上都是WSL本地验证，不证明原生Linux三级恢复、MLT分类或性能收益。测试从旧提交的
695项降到667项，原因是旧实现与专属测试整体退休；活跃MLT、策略、SSD、runner、指标和
离线压缩仍在默认完整集合。

独立auditor已经逐项复验本轮发现，并单独以`3 passed`确认最后的请求/profile事务回滚。
其唯一设计前提是vLLM scheduler保持当前串行所有权；本轮没有引入跨线程调用路径。

## 原生Linux最终候选进度

- 提交：`f5c3ea7d773dd5bdf40cd13fa67dc63a7ecf389d`，detached clean worktree
  `/root/proj21-closeout-f5c3ea7`。
- 原生完整单测：`667 passed in 30.18s`。
- `short-write`：passed，exact，488/1 demote/promote，16 external tokens；失败key先产生
  正字节部分写但未发布。
- `queue-saturation`：passed，exact，402/8 demote/promote，128 external tokens；
  86个写backpressure被正确标为resource-skipped。
- 故障工件：
  `/root/autodl-tmp/proj21-evidence/native-closeout-f5c3ea7-faults-20260724/`。
- MLT首次1 GiB三次均exact但没有SSD read/promotion/external hit。事件级复核确认每次
  8个目标key都在recovery前被容量LRU淘汰；不是MLT、key、payload或promotion缺陷。
- 2 GiB固定工作集`off`通过普通三级门禁：895/8 demote/promote、128 external tokens、
  同key三级链8块。
- `auto`以MLT/native比值1.527正确回退native。该strict run按定义失败，且988次store又
  覆盖2 GiB目标；只作为默认engine分类，不作为MLT或三级正例。
- 首次2 GiB `on`完成MLT双向恢复，但overlay被临时SSD payload填满，出现两批物理ENOSPC，
  因此不计为通过。归档非payload工件并清理可再生SSD数据后，显式XFS root重跑通过全部
  20个strict predicate：581/8 demote/promote、128 external tokens、同key三级链8块。
- 首次MLT工件：
  `/root/autodl-tmp/proj21-evidence/native-closeout-f5c3ea7-mlt-20260724/`。
- 校准工件：
  `/root/autodl-tmp/proj21-evidence/native-closeout-f5c3ea7-mlt-calibrated-r2/`，
  manifest 44文件，SHA256
  `57a5a6d04fa3a01432f306b4da35598f079374ed6e28813a53fcc02c76a59a43`。
- 原始runtime非payload归档：
  `/root/autodl-tmp/proj21-evidence/native-closeout-f5c3ea7-mlt-runtime-metadata-20260724/`，
  manifest 48文件，SHA256
  `4b8cdd1286602fa4dff634dd7b15c7dcd8e455361adc679593285fc603002c57`。
- 完整事实、manifest SHA和C8书面结论见
  `docs/analysis/2026-07-24-native-closeout-qualification.md`。

云端原工作树`/root/proj21`仍保留10个未知未提交源码/测试修改，且开始时落后远端37个
提交；本轮没有覆盖、stash、reset或删除。原生验证只在detached worktree进行。

## 工作流

- 同一不变量的代码、测试和文档组成一个批次。
- 编辑阶段不反复运行全套；批次完成后跑聚焦测试，多个批次稳定后再跑完整集合。
- 大型云端工件只保留run-scoped目录和结构化摘要，Git不提交日志。
- 每个关键节点更新本文件和执行计划；恢复上下文先读这两份文件和当前diff。

## 当前限制

- 原生资格绑定代码提交`f5c3ea7`；当前及后续docs-only提交不自动产生新的运行身份。
- `auto`在当前环境正确fallback，不能宣称默认MLT或MLT性能收益；`on`只证明强制模式功能。
- short-write与queue-saturation已在本轮最终clean提交取得原生通过工件。
- 真实crash phase/restart reconciliation没有安全hook，继续报告`unsupported/N/A`。
- codec当前只有identity；离线压缩未被误接入在线服务。
- 未开始最终性能矩阵、goodput、容量边界或消融。
- 本交接只记录执行状态，不是性能证据。

## 下一条任务

提交`4b712c1`上的锁定v2 low-pressure单模式connectivity已完成480/480、三级链和正确性，
但因promotion queue固定30秒stall而未通过exact arrival：最大dispatch lag 8.34秒，
learn/shift/recall TTFT p95约29.3/29.3/25.7秒。promotion实际SSD load和CPU→GPU p99仅
约135/10.9 ms；96次reservation wait中67次为CPU allocation、29次为owner limit，13次
在约30秒后`queue_stall_fallback`。

失败工件：
`/root/autodl-tmp/proj21-evidence/c8-conditional-4b712c1-20260724/v2-connectivity/`；
内层manifest共14项并通过校验，SHA256为
`5c2490bdcc37b990e6934ba5a40a86e99b96eda7a8efec1d4df8f01595f9187b`；包含driver日志
和内层manifest的外层索引SHA256为
`45b5bca2b6af3585ef03fdcf4fe4adb9b78868adf6463bed60ad2a7ff8036a93`。

根因位于`promotion_stall_timeout_s`同时承担queue resource admission和active I/O
watchdog。请求进入queue后，`lookup()`持续返回`None`，vLLM不会重算；owner limit、CPU
reserve、SSD read slot或CPU allocation失败只在每个scheduler step重试，固定30秒后才
fail-open。SSD load成本已有真实EWMA，却没有参与queue deadline，且reason变化共享同一
盲等上限。

当前候选已完成promotion竞争状态机修复：

- reserve前queue使用稳定请求级wait state与严格FIFO，最大64 waiter；
- 首次原子reservation仍会尝试；资源不可用后，缺少真实成本或预计等待不优于重算则立即
  fail-open，否则deadline取1秒硬上限、重算收益余量和2倍预测等待的最小值；
- reason变化、scheduler重试和策略sticky均不能延长绝对deadline；
- load策略在同一次queue residence只记录一次；fallback仍只作用于本请求，不删除ready
  payload、不破坏shared flight或临时/常规引用；
- before-I/O fallback以单次`prepare_read`临时pin住首个缺口前的连续完整CPU前缀，
  `prepare_load`取得常规引用后释放；长prefix lookup为线性总成本；
- 原30秒stall参数只约束reserve后的active-I/O无进展；
- queue transition与每请求唯一终态延迟分离，并区分before/during I/O fallback。

promotion policy聚焦87项、本地完整`tests/test_saver`713项通过；module boundary、repository
hygiene、compileall和diff check通过。实现提交`a30b155`已正常推送并核对
`origin/gzy`一致，临时Git凭据文件已删除。

当前唯一任务是基于`a30b155`只用同一失败trace做一次最小原生回归，要求30秒queue tail
消失、正确性/物理external hit/引用与exact-arrival不退化。本阶段按用户要求到此收尾，
尚未运行该云端复验；正式goodput、容量、四项指标矩阵、完整消融和比赛性能结论继续冻结。
