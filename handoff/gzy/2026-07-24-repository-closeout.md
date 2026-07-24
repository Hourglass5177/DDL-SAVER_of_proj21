# 2026-07-24 仓库收尾交接

## Scope

- 分支：`gzy`
- 起始提交：`e46527a`
- 当前计划：
  `docs/analysis/2026-07-24-repository-closeout-execution-plan.md`
- 状态：C7原生功能资格关闭；C6首次2048诊断暴露正式runner的请求归属缺陷，修复已完成
  本地验证，等待原生Linux同点复验；4096尚未运行，C8性能测试准入No-Go。最终性能矩阵、
  正式goodput、容量边界和完整消融尚未启动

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

请求归属修复后，本地完整`tests/test_saver`为`678 passed`；compileall、模块边界、
repository hygiene和`git diff --check`同时通过。这里的678是新代码工作树证据，原生Linux
667项仍绑定`f5c3ea7`，二者不得混写。

首次诊断工件：
`/root/autodl-tmp/proj21-evidence/c6-structural-f5c3ea7-20260724/ctx2048`。下一次只以
0.25至0.5 RPS、`max_concurrency=1`和不变的250 ms门禁重跑同一2048 diagnostic；它仍不
能冒充v2 connectivity或正式性能点。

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

当前唯一进行中任务是把请求归属修复提交到`gzy`，再以同一锁定v1 trace低压重跑2048
diagnostic。必须保持`max_dispatch_lag_ms=250`、`max_concurrency=1`、两模式同一offered
rate，并同时满足exact replay、请求/响应ID、策略动作归属、零解析错误和正确commit。若
2048仍失败，保存新证据并停止；只有通过且无未解释结构性退化才运行4096。两点闭合并重新
评审C8前，不得开始正式goodput、容量、四指标矩阵或消融，也不得把本轮诊断数字写入比赛
性能结论。
