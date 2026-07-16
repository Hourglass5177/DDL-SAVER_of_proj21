# DDL-SAVER 协作规范

本文规定所有开发代理和团队成员长期遵守的规则。`CLAUDE.md` 是内容完全一致的伴随规范；长期规则变化时必须在同一提交中同步修改两份文件。

## 0. 语言

- 除技术术语、源文引用、命令、代码标识、许可证文本或外部提交格式必须使用其他语言外，分析、计划、进度更新、评审、交接、提交说明和项目文档均优先使用中文。
- 云端代理应使用中文组织分析和可见的推理摘要。无需公开隐藏的逐步思维，但必须用中文说明结论、证据、取舍、限制和下一步。
- 保留代码标识和外部材料原文，不得为了翻译改变含义。

## 1. 行动前阅读

开始任务时按以下顺序阅读：

1. `AGENTS.md` 或 `CLAUDE.md`。
2. `README.md`、`docs/repository-layout.md`、`docs/design.md`、`docs/reproduction.md`。
3. `docs/contest/比赛摘要.md`，了解评分和提交约束。
4. `docs/advanced_plan.md`、`docs/progress/README.md` 和最新相关阶段报告。
5. `handoff/README.md`、`handoff/gzy/README.md` 和最新交接记录。
6. `experiments/EXPERIMENT_GUIDE.md`、`experiments/BENCHMARK_PITFALLS.md`。
7. 受影响的源代码和测试。

行动前必须记录实际阅读了哪些文件和相关章节。`handoff/` 是频繁变化的执行记录，不是性能结论的证据。实验只有同时包含 commit、环境、命令、原始工件位置和局限时，才可复用为证据。历史报告可供参考，但不能覆盖当前代码和已验证事实。

## 2. 分工与评审边界

| 工作类别 | 主要负责人 | 合并前要求 |
|---|---|---|
| 架构、状态机语义、进程边界、数据持久性、公开契约、benchmark 方法和最终结论 | Codex 或有经验的人类评审者 | 源码评审和聚焦验证 |
| 局部重构、隔离实现、测试、文档、配置、格式和常规缺陷 | Claude/DeepSeek 或其他执行代理 | 触及受保护边界时必须由人类或 Codex 评审 |
| 比赛结论、最终设计、PPT、视频、AI 披露和第三方归属 | 团队成员 | 三人共同审核且结论有证据 |

受保护边界包括：`SAVEROffloadingSpec` 和 legacy `SAVERConnectorV2` 生命周期、完整块 CPU/SSD 协议、跨进程状态、缓存命中口径、指标定义以及 vLLM/LMCache 集成。执行代理可以定位和提出修改，但不得为了让测试通过而擅自改变这些边界、约束或 benchmark 结论。

## 3. 架构不变量

- 不修改 vLLM 源码，只通过受支持的 Connector 和外部 adapter 边界集成。
- 外部缓存正命中必须存在完整 payload，并且已真实恢复到 worker GPU KV cache；只有 catalog 元数据不算命中。
- tensor payload 不得放入 metadata；开放 tail 不得标为完整 block。
- 物理 GPU block ID 和逻辑 block 位置必须分离。key、token offset、前缀保护和策略特征使用规范内容/位置，不能使用 allocator slot。
- 使用 vLLM 默认 Python `hash()` 生成内容 key 时，跨服务 SSD 持久化必须在 vLLM 进程启动前固定 `PYTHONHASHSEED`，并把 hash 算法、seed 身份和持久化模式写入 namespace。随机 hash 只能用于 run-scoped SSD，不能宣称跨重启复用。
- 一个请求的兼容 metadata 不得让另一个请求产生正命中。优先使用 scheduler/worker 一致的 token-content key；全局“最近请求 token”不是缓存索引。
- catalog、payload store、tier ledger、movement state 和 telemetry 必须一致。修改任一组件前先定义所有权和失败行为。
- 主数据路径是 `saver-offload` / `SAVEROffloadingSpec`。新增 CPU、SSD、MLT、namespace 或 tier 生命周期能力只能进入该路径。`SAVERConnectorV2` 仅作为 `saver-v2-legacy` 正确性回归及未迁移实验，不得继续形成第二套主数据面。
- SSD 以完整逻辑 offload block 发布和恢复。保持 namespace 隔离、checksum、write/fsync/rename/index 顺序、staged all-or-nothing load、有界容量和 restart reconciliation。
- SSD明确区分`run`和`restart`持久性：`run`只保证当前服务内可用，允许CRC32、批量提交和省略逐文件/目录强同步；`restart`使用BLAKE2b-128并保持data sync、rename、目录sync、索引提交和稳定hash身份。checksum算法必须进入namespace和文件头。正式性能测点默认使用run-scoped目录，跨服务复用/corruption门禁必须使用restart，二者不能混为同一性能配置。
- SSD读写队列和待写字节分别有界。写侧回压可以跳过可重算的SSD backing并让CPU父任务正常完成，但必须记录resource-skipped，且不得把该key标为SSD resident、physical store或external hit。
- vLLM tiering要求命中prefix的全部block同时在CPU primary ready。并发promotion总工作集超过CPU池时必须串行组装或有界fail-open重算；组装期间已恢复块必须通过vLLM read/load生命周期成对持有引用，直到GPU load取得常规引用。竞争后的恢复backoff必须基于本次观测耗时/竞争数，保留CPU ready命中并单独记录fail-open。当前单owner在多活跃请求时不得新启SSD promotion；owner未ready时出现竞争SSD miss应成对释放pin并抢占转为重算，异步job仍按原生命周期收尾。放宽前必须实现prefix容量预留并通过并发矩阵。禁止直接改ref count、无限`deferred`、promotion thrash或把fallback计为external hit。
- MLT 默认是 capability-gated `auto`。`on` 的资格检查或 CUDA guard roundtrip 失败必须明确启动失败；fallback 必须记录 effective engine，绝不能报告为 MLT。WSL safe-copy 不是原生 Linux MLT 证据。
- vLLM canonical KV tensor 的 `torch.int8` 可只是底层字节页视图，不等于 FP8/int8 量化。MLT 必须从 `AttentionSpec` 读取逻辑 dtype、量化模式、page geometry 和布局后再建立零拷贝逻辑视图；没有量化配置证据不得把 storage dtype 写成 FP8 结论。
- legacy `SAVERConnectorV2` 只能使用文档规定的单进程模式。新主路径使用 vLLM shared offload region，但 multiprocess、多 GPU、TP/PP、多 group 在明确矩阵通过前都属于未验证。
- SAVER external hit 与 vLLM APC/internal `cached_tokens` 必须分开，二者不能互相作为证据。
- `native`零复用基线必须显式关闭vLLM prefix caching，不能依赖版本默认值；观察到APC token的native运行判为无效。
- 策略层只通过 `docs/policy-contract.md` 定义的 `PolicySignals` / `SAVERDecision` 请求动作，不直接修改 payload、索引、ref count 或异步任务状态。观测不到的信号使用 `None`，不得用伪造的 0 参与决策或结论。
- 命中率必须使用物理 token counter，不能从 TTFT 反推。只有经过专用有效工作集边界实验验证后才能报告 context-extension ratio。
- 有效工作集容量必须循环回放并逐请求验证整个唯一前缀集合，不能用单热点保留距离冒充；搜索上限仍通过时只报告下界，边缘候选必须重复确认并在不稳定时回退。
- “平均访问延迟”必须同时保留用户可见的分阶段 TTFT/E2E，以及GPU→CPU、CPU→SSD、SSD→CPU、CPU→GPU成功任务的count/mean/p50/p95/p99；无样本写`N/A`，不能写成0。
- 单配置只报告绝对吞吐，未绑定同配置基线时`throughput_ratio`必须为`N/A`。正式吞吐增幅使用固定prompt trace、Poisson到达和显式TTFT/E2E SLO，搜索满足零错误、正确性门禁和尾延迟约束的最大可持续goodput；SAVER测点还必须有物理外部恢复。
- 有效上下文扩展指固定单请求长度和资源预算下可被再次物理命中的最大KV工作集token数，GPU-only基线为vLLM APC。禁止用逐级增加单请求`max_model_len`直到OOM代替；使用指数扩张建立区间、二分定位边界，并只在最终边界重复确认。
- 恢复正确性必须和相同缓存边界的GPU驻留reference比较，并证明reference真实命中APC；冷态完整prefill与缓存完整块后重算开放tail的输出差异只能作为数值路径诊断，不能单独归因于payload损坏。
- GPU copy 快路径必须保留 fallback 和正确性验证。无法证明精确恢复的快速传输不是命中路径。

## 4. 证据与 benchmark 规则

- 每个结论都要记录环境、commit、模型、connector mode、workload、关键参数、重复次数、原始工件位置和已知限制。
- 功能资格门禁可以按不同存储层的语义使用定点压力和容量，但其性能不得横向比较；正式性能对照必须由同一编排器统一模型、资源预算、trace、到达率和SLO。
- 正式性能编排器必须显式记录SSD持久性模式；默认使用`run`，`restart`只用于持久性收益/代价专项或功能门禁，不能把强持久化结果静默当成默认数据面性能。
- 先报告绝对指标：cold/warm TTFT、吞吐、正确性、external hit block/token、上下文能力、CPU RSS、GPU 增量、SSD I/O、启动时间。比例不能掩盖更差的绝对值。
- 按上下文长度和压力档位分层，不得只依赖总体均值。
- 跨connector对照必须复用完全相同的请求集合和压力计划。根据各服务自己的`num_gpu_blocks`分别生成filler会使结果不可比；应先校准并显式传同一个`--workload-gpu-blocks`。
- `SAVER_LOAD_VERIFY=1` 只是功能配置标签和 legacy SAVER-first 开关；它不会强制主 `saver-offload` 生命周期发生外部恢复。主路径必须同时使用 `--require-offload-roundtrip`，MLT 双向证据必须使用 `--require-mlt-roundtrip`，并由物理事件通过门禁；该环境变量不能作为正常性能配置。
- 单元测试只能证明局部行为，不能证明真实 vLLM 恢复、SSD 持久性或性能收益。APC-first 历史结果在 external telemetry 为零时不能证明 SAVER 回填。
- 原生 Linux 是最终性能证据的权威环境。WSL 仅用于带规定参数的 smoke 和回归。
- 跨进程指标必须 run-scoped 并原子发布，不得使用旧的固定路径 metrics 作为证据。
- 云环境只规定能力下限：GPU 性能级别不低于 RTX 4090、显存不少于 24 GiB、系统内存不少于 90 GiB。实际设备可能是 5090 或其他配置，禁止把某一型号、容量、驱动或速查表硬编码为后续事实。
- 每次正式运行必须实时记录 GPU 型号/UUID/显存、CPU、有效 RAM/cgroup、SSD/文件系统、内核、驱动、CUDA/ROCm、PyTorch、vLLM、LMCache 和模型身份。压力参数必须根据当次探测结果校准。

## 5. 通用工作流程

1. 检查当前实现、测试、文档和未提交变化，不覆盖队友工作。
2. 先说明要修复的不变量或用户行为，再做最小完整修改。
3. 行为变化必须新增或更新聚焦测试，不在 bug fix 中混入无关重构。
4. 先跑最窄有效验证，再跑相关更广测试。
5. 稳定设计决策写入 `docs/`；当前命令、结果、风险和下一步写入 `handoff/gzy/`。
6. 公开结论、运行方法、责任或比赛材料变化时，同步更新 README、reproduction、AI-use、引用和 progress 文档。

宣布问题修复前，同时检查正常路径和失败/部分状态。跨进程、tier movement 或 recovery 修改还要明确检查 restart、重复调用、partial write、并发和指标归属。

## 6. 基础测试与环境纪律

基础单元测试：

```bash
python -m pytest tests/test_saver -q
```

WSL 启动与正确性 smoke（不单独证明三级恢复）：

```bash
/usr/lib/wsl/lib/nvidia-smi
 SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-offload --wsl --model Qwen/Qwen3-1.7B
```

三级恢复使用能制造真实压力的 workload，并添加 `--require-offload-roundtrip`；MLT 双向恢复改用 `--require-mlt-roundtrip`。门禁失败必须保留失败工件，不能以 `exact_match` 或 `promote_count` 单项代替。

只能终止由本 runner 记录且 PID、创建时间和仓库所有权一致的 benchmark 进程组。默认禁止全局按进程名或整个 GPU 设备清理。无法完成的验证必须记录原因，不能伪装成通过。
vLLM shared offload mmap必须由runner按进程树打开文件和本run日志精确归属，服务退出后写`shared_mmap_cleanup.json`。禁止通配符清空`/dev/shm`；无法归属的对象不得删除。

## 7. 文档与交接

- `README.md` 说明参赛项目及证据边界。
- `docs/design.md`、`docs/reproduction.md`、`docs/repository-layout.md` 是长期技术参考。
- `docs/progress/` 保存适合队友和评审阅读的稳定阶段报告。
- `handoff/` 必须提交且团队可读，保存细粒度操作更新，不得包含凭证、私有路径、模型权重、大型原始日志或未经评审的结论。
- 每份 handoff 包含 scope、决策、文件/commit、验证命令、工件位置、证据限制、风险和下一步，并链接长期文档，避免复制大段内容。
- AI 辅助和第三方/LMCache 派生内容按 `docs/ai-usage/README.md` 和 `docs/references/README.md` 披露。

## 8. Git 与安全

- 保留用户和队友修改。没有明确指令不得 reset、force-push、删除工件、stash 或覆盖未知变化。
- 未经明确要求不得创建本地或远端分支。隔离验证可使用 detached clean worktree；报告只发布到指定目标分支并正常 fast-forward push。
- 不得静默替换、跳过或缩小指定验证门禁。门禁不可行或前提错误时保留证据并报告冲突。
- 提交应小、可评审、事实准确，使用 `feat:`、`fix:`、`test:`、`docs:`、`refactor:`、`chore:` 等前缀。
- 凭证不得进入 commit、handoff、源码或 shell history。
- 没有命令和输出证据，不得声称测试运行、问题修复或性能改善。
- `AGENTS.md` 和 `CLAUDE.md` 始终在同一提交同步更新。

## 9. 云端原生 Linux 执行协议

本节专门约束在云电脑运行的执行代理。不要绕过失败门禁，也不要把指定命令替换成更容易通过的测试。

### 9.1 启动与仓库状态

- 云端仓库固定为 `/root/proj21`，目标分支固定为 `gzy`。禁止创建、重命名或推送任何新分支；没有人类明确指令不得合并 `develop` 或 `main`。
- 每次开始先运行：`pwd`、`git status --short --branch`、`git rev-parse HEAD`、`git branch -vv`、`git log -5 --oneline`。
- 逐项列出已有未提交文件。禁止对未知变化执行 reset、clean、checkout、stash、删除或覆盖。
- 工作树干净时，只允许用 `git fetch origin gzy` 和 `git pull --ff-only origin gzy` 更新。遇到非 fast-forward、detached HEAD、错误分支或未知修改时停止并用中文汇报，不能通过新建分支规避。

### 9.2 自主权限

云端代理可以自主执行：

- 检查环境和仓库；按需安装缺失的诊断或测试工具。
- 运行单元、smoke、tier-stress、持久化和聚焦诊断测试。
- 修复有明确证据的局部源代码、配置、runner、测试或文档缺陷。
- 新增聚焦回归测试，更新报告/handoff，制作真实的小提交，并正常推送到 `origin/gzy`。

云端代理不得自主执行：

- 修改已安装的 vLLM、PyTorch、CUDA、LMCache、驱动或系统库源码。
- 为通过测试而改变完整块语义、key identity、namespace 兼容、正命中定义、scheduler/worker 所有权、CPU/SSD 事务顺序或指标定义。
- 把 legacy 路径恢复为默认、静默关闭 MLT、关闭正确性校验、缩小 workload 直到 SSD 不再迁移，或把 APC `cached_tokens` 写成 SAVER hit。
- 功能门禁前运行正式策略、压缩或 MLT 收益消融。
- force-push、改写历史、创建分支、提交凭证/模型权重/大日志或全局清理 GPU 进程。

若判断必须修改受保护边界，应先保存失败命令和原始证据，用中文写清不变量、根因和最小方案，标记等待 Codex/人类评审。可以做易回滚的本地实验，但未经评审不能把它推送为“已完成修复”。

### 9.3 环境证据采集

- 每个测试会话开始时记录时间、hostname、Git commit/dirty、GPU 型号/UUID/总显存、驱动、CUDA runtime、CPU、有效 RAM/cgroup、SSD 设备/文件系统/余量、内核、Python、PyTorch、vLLM、LMCache、模型路径/revision 和相关环境变量。
- 先运行 `nvidia-smi`、`free -h`、`df -hT`、`findmnt`、`uname -a`、包版本探测和简短进程清单。
- 主动发现 conda 环境和本地模型路径，不得猜测。存在 `proj21-vllm` 时优先使用。组装命令前运行 `python src/runtime/saver_bench.py --help`，最终 argv 必须写入工件。
- 原始日志放在 run-scoped `tmp/` 目录；提交的报告指向原始目录和 `MANIFEST.sha256`，不得把大日志复制进 Git。
- 不要主动升级推理栈。只有 pinned 环境确实无法执行门禁且已记录不兼容证据时，才考虑安装/调整依赖。

### 9.4 强制测试顺序

必须按顺序执行，正确性失败时不得继续后续收益测试：

1. 在目标推理环境运行 `python -m pytest tests/test_saver -q`。
2. 使用实际存在的本地模型运行原生 Linux `saver-offload` 短 smoke；`SAVER_LOAD_VERIFY=1` 只标记功能配置，云端禁止添加 `--wsl`，也不得把 smoke 单独写成三级恢复证据。
3. 运行 `tier_stress` 并添加 `--require-offload-roundtrip`：GPU budget 要足以启动 vLLM，SAVER CPU pool 要刻意较小，SSD pool 要有界。根据当次 `num_gpu_blocks` 和 KV geometry 校准，不能通过触发 vLLM 最大请求启动检查失败来制造 SSD 压力。
4. 在完全相同的单 GPU、单模型配置上依次运行 `--mlt-mode off`、`auto`、`on`。`off` 使用 `--require-offload-roundtrip` 建立 native-copy 正确性；`auto/on` 使用 `--require-mlt-roundtrip`，必须记录 requested/effective engine，并由 D2H、H2D 两方向成功事件同时通过。`on` 失败是证据，不能把 fallback 报成 MLT。
5. 每个成功功能运行必须同时满足：零请求错误、`exact_match=true`、`demote_count>0`、`promote_count>0`、SSD physical read/write bytes 均大于零、SAVER physical external-hit tokens 大于零、run ID 一致、commit 正确、dirty 与实际一致。APC counter 不满足这些门禁。
6. 三种传输模式分类后，用固定显式 `--saver-ssd-root` 验证服务重启复用，再验证 corruption/reconciliation。ENOSPC、short-write、cancel、crash、queue saturation 只能通过已有安全 hook 测试；没有 hook 就记录缺口，不得伪造结果。
7. 功能稳定后，才可在关闭 `SAVER_LOAD_VERIFY` 的情况下做少量诊断对照，定位 GPU→CPU、CPU→SSD、SSD→CPU、CPU→GPU、队列和 scheduler wait 成本。这不是正式性能或消融结论。
8. 在 Codex/人类接受原生功能和持久化报告之前，暂缓完整 matrix、context sweep、策略消融和压缩实验。

### 9.5 失败分类、修复和自动重试

- 修改前先把失败分类为：环境/依赖、模型/tokenizer、vLLM 启动容量、workload 压力、SAVER lookup、SSD 事务、GPU transfer/MLT、输出正确性、telemetry 或 runner/reporting。
- 每个失败都保存 `server.log`、command、environment、result JSON、metric shards、traceback 和当时进程状态。
- 全部 connector mode 同样失败时，先用窄 native-vLLM 对照隔离问题；MLT 问题先和 `mlt-mode=off` 比较。
- 同一个失败命令在没有改变代码、配置、环境或前提时最多执行两次。代码修复后必须先跑最窄回归测试，再跑完整单元测试，最后重跑原失败命令。
- 禁止削弱断言、忽略错误请求、手改结果 JSON、清零指标或把压力降到不再触发三级链路来获取通过。
- 由 `saver_bench.py` 管理服务。只能在核对 PID、创建时间、命令、端口和仓库所有权后终止 runner 登记的进程组。共享云主机禁止无作用域的 `pkill -f vllm`、`killall` 和 `fuser -k /dev/nvidia*`。

### 9.6 修改、提交和报告

- 修复前用中文说明违反的不变量、根因证据、计划修改的文件和回归测试。
- 做最小完整修改，提交前检查 `git diff --check` 和完整 diff。不能通过修改测试期待值来掩盖行为错误。
- 源码修复必须重跑原失败命令；无法运行时明确写“未验证”及原因，不能拿单元测试替代真实恢复证据。
- 原始工件留在 `tmp/`。Git 只提交源代码、聚焦测试、简洁长期文档和 handoff。
- handoff 必须包含：scope、起止 commit、环境摘要、精确命令、结果表、工件路径与 SHA256 manifest、修改与 commit、局限、未解决风险和下一步。
- 使用 conventional commit。push 前确认当前分支为 `gzy`、提交范围正确、无意外文件且远端可以 fast-forward；只执行正常 `git push origin gzy`，然后读取 `origin/gzy` 核对远端 hash。
- 一次运行不能证明性能收益。即使结果更差，也要报告绝对 cold/warm TTFT 和吞吐，并明确标记 `SAVER_LOAD_VERIFY=1`、fallback engine、失败/跳过门禁和不可用指标。
