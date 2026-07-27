# 结构性数据路径修复报告

## 1. 结论

本轮没有继续优化已经证明端到端收益不足的“直接恢复到CPU primary”旧路线，而是定位并
修复了真正限制物理复用供给的store frontier，同时压缩run-mode SSD恢复的系统调用链。
原生Qwen3-4B固定点证明：当前结构候选显著增加了真实GPU完成的外部KV恢复，但尚未证明
有效上下文扩展倍数或饱和吞吐提升。

性能证据绑定`e1345eb9349c09e004327915f509313bb371bbc7`；最终本地边界收尾提交为
`04a8ea43a447beb7091da81b25c2ec31e52e0158`。后者只隔离非性能路径并补测试，没有改变
原生点使用的geometric性能路径。

## 2. 根因

旧性能路径的首个owner只接纳16个logical blocks。Qwen3-4B每块16 tokens，因此绝大多数
promotion请求只能获得约256 tokens的可复用供给。此前针对SSD内部copy、worker和遥测的
优化虽降低了SSD load阶段时延，却没有扩大可发布、可逐出和可恢复的前缀，端到端吞吐及
TTFT没有得到核心收益。

run-mode SSD恢复还按block分别读取header和payload，连续slot需要约`2N`次读取系统调用。
这不是命中覆盖的主因，但会放大已被选中恢复块的固定I/O开销。

## 3. 修复

1. `run + adaptive + deferred`性能路径的首轮store frontier默认扩大到64 logical blocks；
   后续owner按factor 4几何扩张。显式CLI设置继续优先。
2. admission后的性能路径只保留从逻辑位置0开始、覆盖完整KV group的容量内前缀，避免把
   不完整group或中间洞交给vLLM。
3. run slab按物理slot排序，把连续slot的header/payload组成受`SC_IOV_MAX`限制的
   `preadv`批次；restart布局和事务不变。
4. 最终审计发现capacity clamp曾错误覆盖linear、restart/eager及关闭admission的路径；
   收尾修复把它严格限制为`admission_enabled && frontier_mode == geometric`，其他路径
   恢复上游oversized原子失败语义。

未修改vLLM源码、SSD restart文件/SQLite schema、codec、checksum语义、GPU/CPU所有权或
真实GPU完成才计external hit的合同。

## 4. 验证

### 4.1 4096 tokens、1 RPS固定点

相对rollback `24d6f513b659d21000a8663f85f4146eb8670a05`：

| 指标 | rollback | 结构候选 | 变化 |
|---|---:|---:|---:|
| external-hit tokens | 14784 | 37456 | +153.35% |
| SSD→GPU完成key | 198 | 635 | +220.71% |
| TTFT p50 | 161.791 ms | 见原始工件 | +1.82% |
| TTFT p95 | 360.550 ms | 见原始工件 | +26.66% |
| 固定点吞吐 | 0.997343 RPS | 0.997643 RPS | +0.03% |
| CPU core-seconds | 471.58 | 488.04 | +3.49% |

两点均受1 RPS arrival限制，因此吞吐差异没有解释力。该点只证明真实物理复用供给显著
扩大。用户明确接受以部分TTFT换取有效上下文、吞吐和真实命中收益；TTFT回退不单独否决
该候选，但必须透明报告。

### 4.2 4096 tokens、2 RPS固定压力点

rollback与候选均480/480、零失败、精确arrival通过，实际吞吐分别为
1.9873/1.9861 RPS，候选变化-0.06%。候选external-hit tokens相对提高26.90%，但TTFT p95
回退43.39%、SLO-goodput回退4.30%。该点证明两者都能跟上2 RPS输入，不能证明候选提高了
饱和吞吐。

### 4.3 无效4 RPS点

单个候选点出现超过250 ms的dispatch lag，破坏精确arrival合同。其表面3.6627 RPS及全部
派生指标均作废；按停止条件没有运行rollback对照、8192或更多速率。

### 4.4 本地正确性收尾

```text
关键三文件：36 passed
tests/test_saver：87 passed
module boundaries：passed
repository hygiene：passed
compileall：passed
git diff --check：passed
独立只读审计：PASS
```

直接回归覆盖geometric完整KV-group、旧路径oversized语义、性能/非性能默认值、连续
`preadv`、`SC_IOV_MAX`分批及cancel/checksum/short-read fail-closed和引用归零。

## 5. 当前收益与限制

已经证明：

- store frontier是此前真实命中覆盖的主要供给瓶颈；
- 当前候选显著扩大了真实SSD→GPU恢复覆盖；
- run-slab向量读取降低SSD load尾延迟，值得保留；
- 非性能路径没有被新capacity clamp误伤。

尚未证明：

- 固定资源下相对APC的有效唯一prefix工作集扩展倍数；
- 在合法arrival、输出正确性和资源窗口下的饱和吞吐提升；
- 正式SLO goodput增幅、容量边界、完整消融或最终跨connector矩阵。

下一阶段只先建立这两个核心指标的可审计最小诊断。arrival、same-boundary、输出、物理恢复
归属或资源合同失败立即停止；不得用无效4 RPS点、单个绝对吞吐或命中总量代替边界结论。

## 6. 有效上下文与吞吐测量链修复

在继续改数据路径前，审计发现原容量runner把两种不同指标混在一起：aggregate
`external_cache_hit_tokens`用于选择“存在外部命中”，逐请求覆盖率却读取只代表GPU APC的
API `cached_tokens`。合法的CPU/SSD恢复可能因此被错误判失败，其他请求的aggregate命中也
可能填补当前请求缺口。旧working-set filler还按字符估算token长度，不能证明每个prefix
严格等长。

当前修复形成`saver.capacity-boundary.v1`固定诊断合同：

1. 使用真实served tokenizer生成严格等长的token ID前缀；高熵nonce位于首个KV block，
   不同prefix的首块LCP必须小于一个block；
2. reference/recovery绑定稳定request ID、run nonce、prefix index、role、prompt token数
   和token-ID SHA；客户端逐请求核对response ID、prompt/output SHA和实际token数；
3. scheduler记录GPU-local token边界，prepare冻结CPU/SSD key、KV group与绝对逻辑位置，
   complete只接受完整KV group和真实GPU完成；
4. runner读取当前run的原始JSONL，逐请求证明GPU与CPU/SSD位置恰好覆盖完整prefix；SSD
   来源还必须逐key满足`ssd_load_complete ≤ 同request promotion_gpu_load_completed ≤
   capacity_external_gpu_load_completed`；
5. raw parse/foreign/未知或失败capacity事件、身份冲突、位置洞、重复key、聚合token或
   completed request归属不一致均fail-closed；合法的全GPU、零external点按0对账，不再被
   缺省值逻辑误判。

arrival replay同时升级为`saver.exact-trace-replay.v2`，保留总dispatch-lag硬门禁，并把
deadline唤醒、客户端semaphore排队和semaphore取得后到HTTP开始三段分别报告。v2保存逐
请求时钟链，消费者按request ID、物化offset和`start_times`复算三段分布及最大dispatch
lag；旧v1、缺失/NaN/负值、长度错位、时序冲突、总lag或分段汇总篡改均fail-closed。这样
下一个固定压力点可以区分服务端饱和与客户端并发上限，不能再复用无效4 RPS点。

当前事件足以证明一个固定点“完整覆盖”，但不足以证明覆盖短缺由容量耗尽导致。策略拒绝、
资源回退、等待超时和后台任务未排空都可能表现为GPU覆盖不足；部分外部prefix命中后尾部
缺失又可能同时存在prepare/complete。因此本轮把所有短缺标为`invalid_measurement`，
`boundary_eligible_failure=false`。正式有效上下文倍数仍需新增权威的逐请求最终lookup终态、
首个缺口位置、`all_tiers_source_absent`原因和reference物化/静默期证据，本次固定诊断不会
虚构容量边界或context factor。

独立审计先后发现并阻断了正式working-set无nonce被新probe误伤、arrival汇总可与逐请求
`start_times`矛盾，以及正式schema/threshold被fixed diagnostic覆盖三类问题；均已修复并
补正反例。最终聚焦capacity/arrival runner与manager生命周期共32项通过，完整
`tests/test_saver`核心集合98项通过，module boundaries、repository hygiene、compileall、
两个关键CLI help和`git diff --check`通过；最终独立审计为`PASS / NO BLOCK`。正式
goodput、容量搜索、完整消融和最终矩阵仍未运行。

## 7. 后续优化边界

只读审计曾提出“SSD staging→CPU primary→MLT pinned staging”双重host copy假设，但既有
性能点显式使用MLT off，实际CPU→GPU路径是vLLM native handler，不执行MLT
`gather_cpu/host_pack`。该假设与当前配置不符，不能据此恢复已经No-Go的direct-primary
路线。

下一步先在clean原生环境运行一个固定working-set诊断，验证新逐请求事件形态；任一门禁失败
立即停止。通过后才可用arrival v2做一个固定饱和区间诊断，先确认瓶颈属于客户端排队、
scheduler处理、SSD队列还是native CPU→GPU搬运，再选择结构优化。没有画像证据时不并行改
executor、promotion状态机或GPU/CPU所有权。

首个原生fixed-fill8诊断绑定`978c12472cbfcc5ecc07cf51d93eae2ef243f2e1`，按门禁失败并
停止：16/16请求的客户端ID、response ID、token/output、资源和commit/dirty均通过，但
16个scheduler capacity事件全被标记为foreign，故point为`invalid_measurement`，没有启动
追加工作集或吞吐点。原始事件确认vLLM manager使用既有有界completion envelope
`cmpl-{stable_client_id}-0-{8hex}`，而oracle错误地只接受client ID逐字相等；同仓库
same-boundary路径已通过唯一、有界正则解析该envelope。

局部修复复用该解析器归一capacity/promotion事件和aggregate completed request ID，同时
保留原manager ID与resolution计数；unmatched或ambiguous仍作为foreign fail-closed。独立
复审补充要求本run全部promotion先解析，额外foreign/ambiguous或`success != true`同样阻断，
SSD链只消费已唯一归属到同一稳定request ID的promotion；相关22项和静态门禁通过，独立
审计`PASS / NO BLOCK`。原失败
工件位于`/root/autodl-tmp/proj21-capacity-fixed-978c124-f8/`，
`competition_metrics.json` SHA256为
`375a54976dc5321601ba242991e3d9cc529b373cbec6a6b09df34f467f6f3017`。该工件没有external
hit、demote或promote，只能证明ID适配缺口，不能提供SSD因果或容量证据。

ID修复提交`3c177b2b2a3831a19e16c9020f2b1bc31588dbbc`上的同配置复验确认解析缺口已经
闭合：16个capacity事件均通过唯一`cmpl_envelope`解析，foreign、parse、unexpected、
capacity/promotion failure均为0，aggregate对账通过。但point仍严格为
`invalid_measurement`：8个reference各有4080 GPU-local tokens，8个recovery的GPU-local、
CPU和SSD恢复均为0。worker确有24次`gpu_to_cpu_complete`，scheduler的24次
`backing_admission`却全部因`backing_cost_unavailable`拒绝，40次
`store_prefix_admission`的`requested_backing_blocks=0`；没有SSD store、publish、load或
promotion。

因此第二次失败不是SSD容量不足、读取慢或事件漏记，而是资格诊断仍继承
`adaptive + deferred`性能默认；fresh run没有store/load/recompute成本样本时不会建立SSD
backing。修复边界只应让`capacity-boundary`诊断显式强制`all + eager`并记录caller请求值与
实际值，正式capacity/throughput继续保持`adaptive + deferred`。生产admission、SSD、
codec和promotion状态机不应为此修改。复验工件位于
`/root/autodl-tmp/proj21-capacity-fixed-3c177b2-f8/`；三项SHA256依次为：

- `competition_metrics.json`：
  `695305270f7c83711da493e9f3b91fc90bd06dcb586581767dec8955e951d0eb`
- `capacity_point.json`：
  `1e2000c9b05fda29205b392fb5b6fd97c3741a9f63d3748c43292d6c72f674d6`
- `single_result.json`：
  `e5ca3f46cd970ef4064a80f0378b1100c26126513137f9d916509098f659b5d2`

按门禁已停止，没有运行吞吐、更多fillers或搜索。当前先修复并本地验证上述诊断资格合同；
在新的独立审计通过前不得再次上云。

### 2026-07-27 暂停检查点

本地未提交第一阶段候选已经完成并通过22项聚焦测试及静态门禁：capacity diagnostic保存
caller requested配置后强制effective `eager + all + diagnostic`，single-result和point
重新核验server contract；缺失或篡改合同均为`invalid_measurement`。正式capacity/
throughput不执行该覆盖，restart的`ssd_root → eager`既有语义未改变。

但进一步源码审计证明该候选尚不足以上云：

- Qwen3-4B 4096-token KV约0.5625 GiB；请求的0.25 GiB CPU primary不能容纳一个完整
  prefix。`all`不走geometric clamp，超限会被上游原子拒绝；
- `all`只扩展store接纳范围，`eager`只控制提交时机，二者都不自动令
  `backing_tier=SSD`；低压CPU store仍可能被`should_persist`过滤；
- 当前SSD因果门禁还缺少同run的`ssd_store_complete`前置证据。

因此未提交候选是“第一阶段合同骨架”，不是完整修复，不得提交、推送或复验。下一步只做：
capacity诊断专属CPU geometry auto-bump、受严格组合约束的force-SSD backing，以及对实际
SSD恢复key的`store → load → 同request promotion → capacity complete`逐key门禁。全局
`all`、正式adaptive/deferred、restart、same-boundary和SSD/codec/promotion状态机保持
不变。完整reference store manifest尚未实现；没有它时不得声称完整工作集均已backed。

## 8. Capacity资格合同第二阶段本地闭合

暂停后的局部实现补齐了三个阻断，但没有修改SSD/codec/promotion状态机：

1. capacity诊断从本地HuggingFace config取得KV bytes/token与dtype，按完整reference
   prefix加`max(8 blocks, 10%)`计算CPU primary最低容量并auto-bump；requested、
   effective、minimum、reference/reserved blocks及geometry全部写入server contract和
   single-result，point consumer独立复算。非capacity诊断不调整预算；
2. 新增`diagnostic_force_ssd_backing`，spec只允许
   `capacity-boundary-v1 + run + eager + all + diagnostic + SSD>0`。policy在该显式标志
   下保留原decision审计字段并强制CPU primary加SSD backing；普通`all`、formal、
   restart和same-boundary不继承；
3. raw oracle不向异步`ssd_store_complete`/`ssd_load_complete`虚构request ID，而是在当前
   run原始shard中以认证capacity completion的物理key绑定唯一恢复请求。每个实际SSD恢复key
   只接受唯一严格`store < load < 同request promotion ≤ capacity complete`链；缺失、迟到、
   重复、失败、load rejected、foreign promotion和跨请求key均fail-closed。

coder和独立tester均执行
`test_core_metrics_and_runner.py + test_core_contracts.py + test_core_executor_and_policy.py`，
结果各为`46 passed`；tester另复核compileall与`git diff --check`通过。最终独立只读审计
结论为`NO-BLOCK`。本结果不包含原生GPU/vLLM复验，也没有完整reference backing manifest；
因此不能据此产生完整工作集backing、容量边界、有效上下文倍数、吞吐或性能收益结论。

## 9. 第二阶段原生fixed-fill8失败与新设计阻断

`5f4e1bfa1931a949c26bf39b1aed5c6df03cfcb2`在新的detached clean worktree
`/root/proj21-capacity-5f4e1bf`完成原生46项聚焦和静态门禁后，只运行一次与历史相同的
8×4096 fixed诊断。新CPU/force/server合同全部生效并通过：requested 0.25 GiB自动提升为
effective/minimum 0.61962890625 GiB，bfloat16 geometry为147456 B/token、256 reference
blocks和282 reserved blocks，effective eager/all/diagnostic/force-SSD均可审计。

本次首次取得真实逐key SSD恢复：recovery 2–7各4096 tokens，合计24576 SSD tokens，全部
满足唯一严格`store < load < 同request promotion ≤ capacity complete`；另有reference 0
从CPU恢复16 tokens，所以aggregate external为24592。oracle没有被aggregate噪声骗过：
recovery 0/1各为0，point保持`invalid_measurement`和`physical_coverage=false`。

原始事件进一步证明三个新的资格设计阻断：

1. 发布顺序未闭合：18个store terminal中的最后三个晚于recovery 0 boundary，其中最后两个也晚于
   recovery 1 boundary；首个SSD load更晚。workload只用固定0.5秒延迟，没有expected
   working-set key的store terminal、index或文件静默屏障，只能证明恢复阶段与全局后台
   发布重叠。晚事件也可能包含miss后的重新store；缺少逐key归属时，不能把前两个miss
   确定归因于发布竞态或容量；
2. 物理几何：当前identity记录下4096-token prefix payload约0.5625 GiB，8份约4.5 GiB；
   4 GiB无法同时容纳。事件账本为2276 completed store blocks、1536 load blocks、456
   evictions；SSD读写指标分别与store/load payload和一致。按key事件时间重放后的终态为
   1820 records，以2,359,356 B/record计为4,294,027,920 B，低于4 GiB 939,376 B，证明
   运行在SSD上限附近；但缺最终lookup reason/完整manifest时仍不能产生
   `capacity_exhausted`；
3. reference边界：上游vLLM对4096 tokens按`num_tokens-1`和16-token block对齐，正常
   GPU-local上限为4080。reference 0的尾部16 tokens来自CPU并触发显式
   `external_load_on_reference`；其余reference也只报告4080。必须先定义reference按正常
   可缓存边界验收还是隔离外部层，不能为了通过而删除fail-closed断言。

run-mode SSD payload按既有`retain=false`清理，导致`MANIFEST.sha256`中5个SSD
SQLite/namespace/run-slab条目事后不可读；所以本run的文件账本为`N/A`。owned mmap清理文件
记录1个mmap删除成功，远端无活动runner；vLLM内部force-kill与一个semaphore
`resource_tracker`警告继续作为cleanup caveat。按停止条件未重跑、未调整fillers、未运行
吞吐、容量搜索或其他实验。

主要工件：

- `/root/autodl-tmp/proj21-capacity-fixed-5f4e1bf-f8/`
- `competition_metrics.json`：
  `56e8cf85f3229f90b7e6946822c55d763c42f8d0605e7efc9b6a6972223054c1`
- `capacity_point.json`：
  `97bf5e456641e0ad6882da3d095578fa374ef78b1957fc709e5d4896d5b59ba0`
- `single_result.json`：
  `ca6d85f61969dd9e376304cae02677965938d3cf4623b77187d3f8c46a2e6e71`
- scheduler raw JSONL：
  `2aa456fc03436865ef76c61fec0633d16345dcfe1af182ddf5563032806e06b0`
- request samples：
  `585fb239166871c70439dad9a8aa3e55d1713eda5e394a80740c2b909869fc3c`

## 10. Benchmark-first本地测量链闭合

针对§9失败，本地候选没有修改SSD/codec/promotion持久化状态机，而是先修复可证伪测量：

1. exact replay v3以完整SSE终态、权威usage、正文SHA和完整outcome partition计数；吞吐
   使用首个实际dispatch到最后终态窗口，另报告steady-state req/input/output/total token；
   client semaphore、deadline和dispatch分位门禁由consumer按逐请求时钟重算。
2. 新增固定RPS诊断入口，只消费显式rate列表、`search_performed=false`，首个门禁失败立即
   停止，不能产生最大可持续goodput或scorecard。
3. working-set contract统一采用
   `floor((prompt_tokens-1)/block_tokens)*block_tokens`。Qwen3-4B的2048/4096/8192
   分别报告2032/4080/8176；KV bytes、工作集token和SSD最低payload在发请求前核对，缺失
   contract时有效上下文为`N/A`而非回退到完整prompt长度。
4. capacity warmup新增认证materialize角色；scheduler requested和primary实际selection
   分账累计。完整prompt store geometry与APC可复用geometry分离；runner等待完整requested
   集合的本run成功store terminal，再允许recovery。reference使用vLLM正常GPU APC边界并
   阻断CPU/SSD尾块干扰。

最终核心集合`120 passed`，module boundaries、repository hygiene、compileall、两个CLI
help和diff检查通过。tester推动修复cacheable off-by-one、working-set误报、timeout误计和
正文完整性；auditor推动补齐SAVER专属SSD preflight及固定RPS禁止`phase=all`越级的直接
回归，最终总评`PASS`。以上仅是本地测量/资格候选，没有原生GPU证据、吞吐提升、有效上下文
倍数或容量边界结论；正式搜索和矩阵仍冻结。

## 11. `d32dd7d`原生fixed-fill6失败与物化分账修复

云端clean worktree`/root/proj21-bench-d32dd7d`绑定
`d32dd7da623b9082781a2d06fb1e045f76a3779a`，环境和Qwen3-4B tokenizer身份已记录；同commit
120项核心测试及静态门禁通过。只运行一次6×4096、CPU requested 0.25 GiB、SSD 4 GiB、
MLT off的固定资格点。6×4080 cacheable KV约3.36 GiB，preflight通过；没有运行搜索或吞吐。

point在recovery前以`incomplete_store_manifest`失败关闭。raw账本给出直接根因：

- 4096-token materialize的scheduler store geometry为256 blocks，但vLLM APC/recovery
  上限为`floor((4096-1)/16)=255` blocks即4080 tokens；旧finalizer错误要求selected数量
  严格等于255，使完整256-key prefix 0也失败；
- prefix 1–5第二个128-block批次在CPU背压时primary返回`None`，但prefix 1–4相同requested
  key随后由reference路径获得本run成功SSD completion；不能把primary admission当SSD覆盖；
- 停止时共有11×128=1408个成功SSD store keys，完整目标6×256=1536，恰缺prefix 5最后
  128-key异步terminal。旧oracle在其完成前立即fatal，未发送任何recovery。

局部修复把requested、primary-selected与SSD-completed三层分开：final按完整store geometry
`floor(prompt_tokens/block_tokens)×KV groups`核对requested；primary `None`只保留诊断状态；
barrier仅在当前run成功`ssd_store_complete.completed_key_ids`覆盖全部requested后放行。
policy/resource skip、foreign/parse、非法或回退manifest继续fail-closed，pending继续等待。
APC/recovery仍使用255/4080，不把尾块计为命中。SSD/codec/promotion状态机未改。当前两份
受影响测试53项、完整核心集合122项、module boundaries、repository hygiene、compileall、
两个CLI help和diff检查通过；独立auditor最终`PASS`。下一步只提交推送后复验一次相同
6×4096固定资格，仍失败则立即停止，不运行吞吐。

失败工件：

- `/root/autodl-tmp/proj21-capacity-fixed-d32dd7d-f6/`
- `competition_metrics.json`：
  `4b097ac37f99bb34a8c3862ff7913803485bff67882d50aed281f764a76a14f3`
- `capacity_point.json`：
  `4db7cba867dd485c8f41d9132d2d85ea54d0799611212b3144e25653ed638421`
- `run_status.json`：
  `0c942cac07a071823e8d6a7070a61c13351276b474efd3ccf5fd17feecb34d8a`
- scheduler raw JSONL：
  `d8f99fb18209897a0d5f0bfe376a4ae80fbee8d7c001269ae5c646f57da1df38`

run-mode SSD payload已清理，结束后无活动vLLM/SAVER进程；server仍有一个semaphore
`resource_tracker`清理警告，单列为cleanup caveat。该工件不能产生容量、有效上下文或性能
结论，修复独立审计闭合前不得复验。

修复经独立auditor`PASS`后提交推送为
`be43a51aab540f23be3541f55fbfd506b944daa1`。新的clean worktree
`/root/proj21-bench-be43a51`先通过53项受影响测试及静态门禁，再只复验一次相同fixed-fill6。
三层分账按设计生效，所有final manifest均成功；但barrier在30秒deadline仍保持fail-closed：

- requested总目标为6×256=1536 keys，primary-selected为256+5×128=896；
- 本run成功SSD completion为11×128=1408 keys；
- prefix 0–4各自requested覆盖256/256；prefix 5为128/256，缺失128恰等于其未被primary
  接纳的后半集合；
- 没有recovery请求、external hit或吞吐点，point仍为`invalid_measurement`。

这证明延长barrier无效：缺失key未提交SSD store，而不是terminal迟到。当前CPU auto-bump为
281 blocks，即255 cacheable blocks加10%余量；materialize实际需要256 store blocks，且前一
128-block cascade在途时下一请求需要至少384 staging blocks才能完整接纳。下一设计应只在
capacity诊断内显式绑定“完整store prefix + 最大在途store批次”的CPU几何，或隔离
materialize/reference驻留；不得降低requested覆盖合同。相同物理失败已出现两次，本阶段按
停止条件不再复验，等待新的明确指令。

复验工件：

- `/root/autodl-tmp/proj21-capacity-fixed-be43a51-f6/`
- `competition_metrics.json`：
  `37153ae1d7e29610f4ed904ad0336872fba0346e2296af39b2f4d3e14b6f778e`
- `capacity_point.json`：
  `ec9ce8e7a0ab163f2c6a9031a0dc93fae4567f7304e9d3354b3f73715d4ee838`
- `run_status.json`：
  `e16b9d842b317ab7d14a510db89bc2d2324da60cf37fd45421f8e93d7b482b46`
- scheduler raw JSONL：
  `2f2dfad8755382a7bb51215d12fc9ccdd943096b352a909b29c612d7f21b361f`

run-mode SSD payload已清理，结束后无活动vLLM/SAVER进程，数据盘约余25 GiB；一个semaphore
`resource_tracker`警告继续单列为cleanup caveat。SSH控制连接已关闭。

## 12. capacity staging逐prefix隔离候选

对`be43a51`的1408/1536失败继续只读复核后，确认128 blocks只是该次vLLM分块预填充的
观测值，不是runner显式参数约束的最大在途store批次。直接把CPU pool改成384、512或640
会把偶然批次固化成资源合同，既不能保证以后不再失败，也会过配资格资源。

本地候选改为在编排层消除跨prefix在途状态：每个materialize请求结束后，runner等待该
prefix及之前所有prefix的final requested keys全部取得当前run成功SSD store terminal，
然后才发送对应reference和下一prefix；recovery前总barrier不变。于是CPU pool只需容纳
一个完整materialization prefix，几何为
`ceil(context_len / block_tokens)`，4096/16为256 blocks；APC reference/recovery仍是
`floor((context_len - 1) / block_tokens)`即255 blocks/4080 tokens，两者不再混用。

该改动只涉及capacity诊断runner、证据字段和competition consumer，没有修改
SSD/codec/promotion/vLLM或正式性能路径。逐prefix barrier列表必须按0..N-1完整、顺序一致
且全部ready，最终oracle还继续要求全工作集barrier和逐key物理恢复因果链，aggregate不能
绕过。

本地证据：

- coder聚焦8项及受影响文件41项通过；
- tester独立复核41项、14项contract、9项capacity lifecycle以及全部静态门禁通过；
- 最终核心集合`124 passed in 6.82s`；
- auditor额外5项聚焦负例通过，总评`PASS`并允许一次clean fixed-fill6原生资格。其两项
  非阻断建议只增强手工篡改工件防护，没有未篡改真实run的假接受路径，按当前性能优先边界
  不继续堆叠防御检查。

当前仅能说明本地合同闭合。真实vLLM CPU allocator能否在单prefix pool上完成旧prefix释放
和下一prefix置换，必须由一个新的clean 6×4096 fixed资格验证；在1536 requested SSD
completion及6条store→load→promotion→GPU complete因果链全部成立前，不得进入固定RPS，
更不得产生容量、有效上下文或性能claim。

## 13. `eced25b`原生逐prefix barrier自锁

`eced25b9913b510cfbcada8c358c3e8982b06150`提交推送后，云端建立
`/root/proj21-capacity-eced25b` detached clean worktree。原生聚焦8项及module
boundaries/repository hygiene通过；preflight绑定RTX 4090、driver 595.58.03、12 CPU
quota、90 GiB memory cgroup、vLLM 0.23.0、torch 2.11.0+cu130和既有Qwen3-4B snapshot。

相同fixed-fill6只运行一次并在第一个prefix停止：

- scheduler boundary成功，两个materialization manifest分别累计128和256 requested/
  selected keys，final manifest为256/256；
- worker完成两次128-block、各2048-token GPU→CPU，合计4096 tokens；
- 随后客户端在发送任何reference/下一prefix前等待逐prefix barrier；30秒内没有任何
  `ssd_store_complete`，barrier报告completed 0/256并TimeoutError；
- raw事件无parse error、foreign run、store failure或load rejected；整个run没有reference、
  recovery、external hit或吞吐。

这说明当前SSD backing cascade需要后续scheduler/connector进展点，不能在客户端停止发请求
后仅靠后台时间推进。原“每个materialize后静默drain再reference”的架构假设被原生证据
否定，不能通过延长timeout或增加CPU解决。资格已按门禁停止，没有重跑或固定RPS。

工件：

- root：`/root/autodl-tmp/proj21-capacity-fixed-eced25b-f6/`
- preflight SHA：
  `3f4b421f73da8e2a76f0c77d4f6a64a084ffcc1838f74fadcae0155bc027861e`
- `competition_metrics.json`：
  `82a00d8fa6d98b910a22991df3df4f153f7b3aaf7bdce80a361a28355bedc064`
- `capacity_point.json`：
  `884f164431270192196c813368eb89c25c4ef02b40643c860bb64e422470560a`
- `run_status.json`：
  `b3a43d7315272ae7272d15ee4360c3aa7e72ae355831352c1dcd529a7f5a5a70`
- scheduler raw JSONL：
  `4ccce25d9e9bfcd2c9bf0d944cffe5098d28f3b0d4f84c46478ee272e0266905`
- worker raw JSONL：
  `c78430b786aa252a6a1dd907d6595a6c6f22397989ca8edbcdad1bce97af0610`

run-mode SSD payload已清理，远端没有活动runner；server shutdown仍记录vLLM内部force-kill
和一个semaphore `resource_tracker`警告，不能据此归因为SAVER泄漏。下一步仅做只读调用链
追踪，确认哪一种有界诊断progress事件能触发cascade且不污染reference/恢复归属；形成新的
书面Go前不实现第二候选。

## 14. `9602b30`资格闭合与固定吞吐正收益

`9602b30`用scheduler progress请求解除静默barrier自锁后，唯一一次6×4096原生资格通过：
1536 requested keys全部取得本run成功SSD completion，6个recovery各有4096
SSD→GPU tokens，逐key`store < load < same-request promotion ≤ complete`闭合。该结果
只关闭原生资格，不是有效上下文容量边界。

随后在同一4096-token、80-request、seed 42、2/3 RPS固定trace上取得开发期配对：

| fixed point | native | SAVER | 变化 |
|---|---:|---:|---:|
| 2 RPS raw throughput | 1.9794 | 1.9823 | +0.15% |
| 2 RPS SLO goodput | 1.9794 | 1.9823 | +0.15% |
| 3 RPS raw throughput | 2.9317 | 2.9736 | +1.43% |
| 3 RPS SLO goodput | 2.2721 | 2.9736 | +30.88% |
| 3 RPS TTFT p95 | 1331.0 ms | 675.8 ms | -49.23% |

2 RPS是arrival-limited平坦区；3 RPS的native GPU p95已达100%，SLO fraction仅0.775，
而SAVER仍跟上arrival且SLO fraction为1.0。因此目前可以严格声称：SAVER在一个固定压力
诊断点跨过native的1秒TTFT SLO，并显著提高该点goodput。不能声称最大可持续边界、稳定
优于native或由SSD层单独产生全部收益，因为本次只有一次、没有顺序平衡，且SAVER还启用了
GPU APC。

## 15. 下一结构性短板：搬运放大而非“SSD完全无收益”

SAVER点的真实SSD证据与低效同时存在：

- 2 RPS：4880 external-hit tokens、241 SSD→GPU keys，写/读约1.253/0.720 GB，
  movement amplification 11.23×；
- 3 RPS：3104 external-hit tokens、129 SSD→GPU keys，写/读约0.722/0.458 GB，
  movement amplification 16.26×；
- external-ready tokens分别为11024/10368，但该指标是CPU primary lookup正命中，
  不是SSD lookup-positive，不能与external hit直接相减推断SSD损失；
- store policy accepted约1620次，同时约5056次因
  `first_request_probation_limit`拒绝，GPU→CPU与SSD admission/实际复用之间存在明显损耗。

这改变了优化问题：当前不是继续堆门禁，也不是证明SSD路径毫无价值，而是减少“为很少的
最终命中搬运大量KV”的写放大和无效GPU→CPU/SSD工作。实施前必须先沿当前代码逐层区分：
vLLM主生命周期必需的GPU→CPU offload、SAVER SSD backing写入、策略拒绝、CPU-ready
lookup、SSD load flight与最终promotion；不能把不同层计数直接相减后误判成某个函数的浪费。

测量工具也要先修：fixed-throughput point的`measurement_valid`必须独立于
`sustainable/SLO passed`。合法的baseline饱和是有效结果，不能阻止同rate候选；正式
goodput search继续用`sustainable`判边界。该修复只改变诊断编排和schema，不改变热数据面。

### 15.1 既有3 RPS事件的cohort反事实

不新增实验，直接复核原始scheduler/worker JSONL后得到：

- 2461个GPU→CPU blocks对应194个真实CPU→GPU complete blocks；其中129个有
  `promotion_gpu_load_completed`归属，故其余65个是CPU primary恢复；
- 648个`external_ready` blocks仅表示CPU primary lookup正命中，不能替代真实GPU恢复；
- CPU压力≥0.8的请求中，当前首轮64-block frontier在第16块之后接纳1151个唯一块；
  后续240个有access、131个有reuse、144个取得SSD backing，48个真实从SSD load；
- 这48个占本点全部129个SSD load的37.2%。但候选把首owner base缩到16后，第二owner会按
  factor 4重新扩到64；当前aggregate没有canonical-owner时序，不能判断这些块会丢失、延迟
  还是被重新接纳。因此这里只能证明风险未排除，不能声称候选必然删除这48个load；
- 306个backing块中，277个有明确reuse反馈；其余29个只有access、没有reuse，且窗口内0个
  被load。即使全部安全删除，SSD写上界也只减少9.5%，并受工作负载结束右删失影响。

架构评审因此对立即修改默认数据面给出No-Go。候选一“高压首owner缩窄frontier”缺少
canonical-owner时序反事实，命中风险尚未排除；候选二“按reuse cohort拆分backing升级”
只有较小内部写上界，尚无5%端到端
收益依据。本轮正确动作是保留已经证明3 RPS SLO-goodput正收益的数据面，只修测量合同和
文档漂移，不为了显示代码量制造新的策略分支。

### 15.2 fixed-throughput测量合同闭合

最终实现将`measurement_valid`与`slo_sustainable`分开：合法饱和点继续固定配对，只有
arrival、身份/输出、资源、clean commit、物理复用或raw吞吐证据无效才停止。raw的
request/input/output/total-token throughput和request goodput必须完整、有限、非负；
声明steady-state后同样完整校验。该门禁同时进入正式point的`passed`，因此非法raw不能
成为正式边界或performance claim。fixed summary只对有效测量取median，并在聚合层再次
fail-closed。

参数化覆盖missing/NaN/Inf/negative及正式point反例；最终当前全量为134 passed，静态门禁
通过，tester和auditor均为`NO-BLOCK`。该修改只修runner分类与证据，不改变SAVER热数据面，
故不重复已有Qwen3-4B固定点。
