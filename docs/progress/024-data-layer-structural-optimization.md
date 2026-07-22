# 数据层结构优化与正式证据合同

本阶段围绕“先关闭数据层结构性短板，再运行最终系统矩阵”完成一组相互配合的实现。目标不是
用微调掩盖4096及高压负载下的开销，而是减少run冷层事务放大、合并重叠恢复、闭合取消与
迟到完成状态、限制后台写预算，并让比赛四项指标和正式在线trace能够直接审计。

## 数据面结构变化

### run与restart物理分离

- `run`改为服务内预分配定长slot slab和进程内catalog，使用CRC32 slot header；按有界字节
  条带执行`pwritev/preadv`，避免每个block创建文件、rename和提交SQLite。
- run store只有全部条带成功才发布该job catalog；失败时整job不可见并归还slot。restart
  store按完整key原子发布，批次可部分失败，`completed_key_ids`只含已rename/index/catalog
  发布的key。run/restart load都先读入job级staging，全部成功且未取消后才写CPU primary。
- `restart`继续使用独立不可变文件、BLAKE2b-128、临时文件、原子rename、目录同步和SQLite
  索引。run优化没有降低跨服务持久化、corruption或reconciliation合同。
- 读/写job、队列task、待读/写bytes保持有界。写预算不足时只跳过可重算backing并记录
  resource-skipped，不伪装成resident、physical store或命中。
- 并发store把key分为existing、其他job持有的pending和本job的new：pending物理写合流，new
  继续提交；run背压只失败new账目，不覆盖pending owner的inflight/resident终态。
- run纯existing duplicate在分类后无I/O成功返回，不受无关写队列满影响，也不产生虚假的
  backpressure/resource-skipped事件。
- staging分配异常会回滚read-byte/job/active-ref；活动run slot从catalog移除后先retire，直到
  最后一个引用释放才复用。主动取消不再把有效restart payload误报为corruption/quarantine。

### promotion共享与失败闭合

- 相同物理key同时最多一个promotion flight；重叠请求加入consumer集合，不重复SSD读取。
- 每个请求等待自己依赖的全部private/shared flight，并在全部发布后取得独立临时pin；正式
  GPU load取得常规引用后再释放组装pin。
- consumer取消不影响其他consumer；最后一个consumer离开才取消底层job。executor区分排队
  取消、运行标记和已终态，迟到完成不得重新发布CPU ready。
- 活跃owner、SSD read slot和所有活跃prefix物理key并集共同受限。失败、超时、请求结束和
  shutdown成对释放CPU分配、slot、pin、flight token和引用。
- 对单KV group且`block_size_factor=1`的已资格几何，超大prefix可以只恢复从起点开始的最大
  完整逻辑前缀，尾部明确重算；其他几何继续整请求fail-open，不能恢复中间洞或半个group。
- reserve前会对完整选中prefix按primary、active flight、secondary重新分类，消除scan与预留
  之间的状态漂移；重分类后的真miss以`source_missing_after_revalidation`整请求fail-open。

### 后台写与公平策略基线

- deferred backing储备由已backed/inflight块、CPU比例和近期store burst的有界衰减EWMA共同
  决定，避免一次长请求永久抬高写目标；任何等待promotion或前台SSD read继续享有优先级。
- `policy_mode=lru`保留与SAVER相同的CPU/SSD准入、backing、load和失败合同，但不构造或执行
  Ghost/FTRL、权重更新、学习feedback和详细feature训练；淘汰严格使用LRU候选顺序。这样
  后续“静态LRU vs在线策略”消融不会让LRU暗中承担SAVER学习开销。
- LRU primary现与SAVER共享完整deferred/urgent backing生命周期，不会逐出尚未安全backed的块；
  尚无该ownership合同的`arc + deferred`组合在配置阶段明确拒绝。
- summary模式的高频external lookup支持`event_count`批量聚合，逻辑计数不因减少JSONL行数
  而变化。

## 正式trace与指标

- 正式trace v2固定为480请求：RAG、长对话、Agent、代码扫描、多租户、冷热迁移6个场景，
  `cold_start/learn/shift/adapt/recall`5个阶段，每cell 16个显式角色。
- 角色覆盖exact repeat、同prefix不同tail、热/温/竞争prefix、一次性冷噪声和控制请求；每个
  场景形成A→B→A回访，多租户prefix和validation group保持单一owner。
- manifest记录schema、tokenizer/content adapter、prefix catalog、coverage、trace SHA以及
  一个固定arrival profile及其`arrival_profile.offsets_sha256`。`low_pressure`、`poisson`、
  `high_burst`必须分别物化，不能在同一manifest中事后选择。初始内容由项目自有synthetic
  adapter生成，不自动下载外部数据。
- 生成器版本6对同group全部最终prompt token-ID求LCP，reported prefix取声明上限与LCP较小
  值，suffix补足；catalog记录reported/LCP token数和LCP token-ID SHA。WSL已离线物化
  `tmp/formal-adaptive-v2-wsl-20260722/`：480请求均为4096 prompt tokens，6场景×5阶段×16
  角色，`coverage.contract=formal-adaptive-v2`；trace SHA为
  `47c3ccd6aa224e4d34ae76d7ddb9dc766e4a42a000d78acdec19888259645a7d`，high-burst
  `arrival_profile.offsets_sha256`为
  `9c293126a9a0681ab164baac81052316488682ebcc2564f4d87804d04659d309`。这不是服务或性能证据。
- 280条prefix/suffix为3968/128，200条为3967/129；144个group中8个边界敏感group报告3967。
  当次model-path tokenizer的runtime复核`verified=true`，实际group LCP最小3967、最大4096；
  tokenizer identity、LCP长度或SHA不一致都会拒绝，结果写入`token_lcp_verification`。复核后
  重新读取的完整manifest对象也必须完全一致，不能只比较trace SHA。
- `replay_adaptive_trace.py`按物化offset发送请求，RPS搜索只整体缩放offset；保存并核对请求/
  响应ID、trace SHA、scaled-offset SHA、dispatch lag、token长度和逐请求延迟。
- 每个point生成reuse ledger。APC只有在响应提供严格对齐的`cached_tokens`数组时才逐请求
  归属；SAVER/LMCache当前run级物理counter只形成同trace聚合分子，不伪造逐请求物理命中。
- `competition_metrics.json.scorecard`按`native`、`apc`、`lmcache-cpu`、`saver-offload`直接
  给出KV命中率、平均访问延迟、有效上下文扩展倍数、吞吐增幅及系统开销。每项带
  `value/unit/source/valid/unavailable_reason`，缺证据保持N/A，不生成掩盖取舍的综合总分。
- KV命中source按mode白名单核验，未知/借用/不一致来源即N/A；外部trace的请求数默认从JSONL
  自动推断，显式`--num-prompts`与实际长度不符时拒绝，避免v1/v2被遗留默认值截断。
- qualification gate进一步要求`cache_hit_tokens/rate`与SAVER external、LMCache retrieved、
  APC API或native零命中的原始counter逐mode一致；NaN/Inf、负数、非整数token、hit>eligible
  或rate不一致直接拒绝。SAVER迁移latency count和LMCache retrieve count必须为正整数，APC
  external counter必须为0，不能只信任汇总valid标志。
- 三级权威事件升级为`promotion_gpu_load_completed`。聚合器按timestamp和同物理key验证
  SSD load→GPU complete，同run再验证store→load→GPU complete；prepared只作诊断。因果未
  闭合时即使有SSD读取，也只报告`cpu_or_ssd_unattributed`。
- 普通键级链保留restart部分失败批次中`completed_key_ids`指向的真实已发布key；严格功能门禁
  仍要求SSD store/load failure均为0，部分成功不能冒充资格通过。

## 验证与证据边界

本阶段实现配套增加了run slab/条带I/O、取消、共享flight、部分prefix、backing预算、公平LRU、
trace v2、exact replay、reuse ledger和scorecard测试。经过多轮聚焦审计与修复后，本轮收口
内容的最终本地完整回归为：

```bash
python -m pytest tests/test_saver -q
# 491 passed in 14.50s

python -m compileall -q src/integration/vllm/offloading src/runtime experiments
git diff --check
# 均通过
```

WSL smoke为`5/5`成功且`exact_match=true`，但没有SSD迁移或外部恢复，只能作为启动/正确性
证据。上述491项本地回归和离线trace物化也都不能替代原生Linux服务级恢复或性能测试。

本阶段没有运行原生Linux最终矩阵、正式480请求goodput搜索、有效工作集边界或三arrival-profile
对照，也没有形成新的性能收益结论。当前不能宣称吞吐/goodput/SLO已追平基线、命中率提高、
上下文扩展倍数成立或系统开销下降。旧原生三级、restart、corruption和MLT证据只证明对应历史
clean commit，不能替代本轮结构变化的复验。

## 下一步

1. 本地完整回归已完成；若后续代码继续变化，先复跑聚焦/完整回归并独立审计取消、引用、
   slot和catalog终态，再形成新的稳定检查点。
2. 在动态原生Linux环境只跑最小高信息量门禁：run/restart完整块往返、corruption/取消/
   backpressure、重叠consumer与部分prefix exact；失败先修，不进入最终矩阵。
3. 数据层门禁稳定后，用锁定v2 trace做一次低压力exact replay连通性检查，确认ID、offset、
   reuse ledger、scorecard N/A和资源归属合同。
4. 只有开发就绪门槛全部满足后，才运行正式多profile、多mode、重复RPS/容量边界矩阵并形成
   性能、适应性和系统开销结论。
