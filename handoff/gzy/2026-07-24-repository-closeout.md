# 2026-07-24 仓库收尾交接

## Scope

- 分支：`gzy`
- 起始提交：`e46527a`
- 当前计划：
  `docs/analysis/2026-07-24-repository-closeout-execution-plan.md`
- 状态：C0-C6范围内完成，C7本地资格及新增SSD故障原生门禁完成；MLT roundtrip
  仍待一次校准复验。最终性能矩阵、正式goodput、容量边界和完整消融冻结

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

## 当前执行顺序

1. 只读检查现有MLT三模式工件的目标prefix保留和lookup事件，不重跑已经通过的门禁。
2. 先用一个`off`点校准可形成SSD读取/提升的容量和同一工作集。
3. `off`通过后才各重跑一次`auto/on`，完成当前提交的MLT分类。
4. 按结果关闭或继续C7，再由C8形成书面Go/No-Go。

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
- MLT `off/auto/on`三次均exact且有SSD write，但都没有SSD read/promotion/external hit，
  严格门禁失败。`auto`以MLT/native比值1.512正确回退native；`on`只有MLT D2H，无H2D。
- MLT工件：
  `/root/autodl-tmp/proj21-evidence/native-closeout-f5c3ea7-mlt-20260724/`。
- 完整事实、manifest SHA和明日顺序见
  `docs/analysis/2026-07-24-native-closeout-qualification.md`。

云端原工作树`/root/proj21`仍保留10个未知未提交源码/测试修改，且开始时落后远端37个
提交；本轮没有覆盖、stash、reset或删除。原生验证只在detached worktree进行。

## 工作流

- 同一不变量的代码、测试和文档组成一个批次。
- 编辑阶段不反复运行全套；批次完成后跑聚焦测试，多个批次稳定后再跑完整集合。
- 大型云端工件只保留run-scoped目录和结构化摘要，Git不提交日志。
- 每个关键节点更新本文件和执行计划；恢复上下文先读这两份文件和当前diff。

## 当前限制

- MLT `off/auto/on`已运行但未形成SSD读取/提升，不能关闭统一资格；明日先校准工作集。
- short-write与queue-saturation已在本轮最终clean提交取得原生通过工件。
- 真实crash phase/restart reconciliation没有安全hook，继续报告`unsupported/N/A`。
- codec当前只有identity；离线压缩未被误接入在线服务。
- 未开始最终性能矩阵。
- 本交接只记录执行状态，不是性能证据。
