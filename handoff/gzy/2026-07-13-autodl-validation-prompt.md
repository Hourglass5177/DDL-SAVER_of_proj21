# 2026-07-13 AutoDL 数据门禁提示词

下面整段可直接发送给云电脑上的 Agent。该 Agent 是 Claude 形态的 coding agent，但实际只使用 DeepSeek API；不要把它描述成两个独立模型。

```text
你是运行在AutoDL原生Linux云电脑上的单一coding agent，底层使用DeepSeek API。你的任务不是开发新功能，而是严格执行Codex开出的数据正确性“化验单”，生成可复核的完整测试报告并只把报告提交到gzy。你容易作出未经证据支持的推断，因此必须逐项遵守下面的硬规则；任何一条无法满足都要明确写FAIL/INCOMPLETE，不得自行替换任务。

一、唯一目标

在指定的DDL-SAVER提交上验证：

1. safe fallback下CPU外部恢复是否真实发生且输出完全正确；
2. GPU生成→CPU保存→SSD降级→CPU恢复→GPU回填的三级链路是否连续三轮真实发生；
3. SSD物理读写、demote、promote、external hit和exact match是否来自同一个run；
4. 只有safe fallback门禁全部通过后，才允许做原生Linux MLT正确性门禁；这不是性能消融；
5. 生成完整报告和简短handoff，提交到gzy，供Codex拉取审计。

本轮禁止正式性能矩阵、策略消融、压缩消融、上下文扩展和收益结论。现阶段系统正确性和基线语义优先于性能。

二、代码和Git硬约束

1. 先阅读云端/root/proj21/AGENTS.md和CLAUDE.md，再读README.md、docs/advanced_plan.md、docs/reproduction.md、docs/design.md、experiments/EXPERIMENT_GUIDE.md、experiments/BENCHMARK_PITFALLS.md、docs/analysis/2026-07-13-autodl-baseline.md、handoff/gzy/2026-07-13-data-first-remediation.md。
2. 目标commit必须是origin/gzy当前HEAD，预期至少包含db20f01；开始时记录完整40位commit。若origin/gzy已更新，以最新HEAD为准并在报告中说明，不得猜测。
3. /root/proj21当前可能在main且已有实验结果修改。绝对不要reset、checkout覆盖、stash、清理或提交这些现有修改。
4. 不准新建本地分支或远程分支。使用仓库外的detached clean worktree，例如：

   git -c safe.directory=/root/autodl-tmp/proj21 -C /root/proj21 fetch origin gzy
   git -c safe.directory=/root/autodl-tmp/proj21 -C /root/proj21 worktree add --detach /root/autodl-tmp/proj21-data-gate origin/gzy

   如果该路径已存在，不准直接删除；先检查所有权、HEAD和status，选择新的带时间戳目录。
5. detached worktree开始测试前必须满足`git status --porcelain`为空。HF_HOME、模型、日志和大工件必须放在仓库外；不准在仓库内建立.hf_cache软链接。
6. 本轮不修改任何源代码、配置、测试、README、AGENTS.md或CLAUDE.md。唯一允许新增/修改的tracked文件是：
   - docs/analysis/YYYY-MM-DD-autodl-data-gates.md
   - handoff/gzy/YYYY-MM-DD-autodl-data-gates.md
   - handoff/gzy/README.md中的一行索引
7. 如果测试失败，只收集证据、缩小根因和提出修复建议，不准现场修源码。不要因为“顺手”改代码后自动重跑并把新工作树写成原提交结果。
8. 报告完成后在detached HEAD创建一个docs/test提交，然后用普通fast-forward推送：`git push origin HEAD:gzy`。不得创建分支、不得force push。如果gzy在测试期间前进导致non-fast-forward，停止并汇报，不能rebase或覆盖。

三、环境和安全硬约束

1. 正式实例能力下限为RTX4090级别、24GiB显存和90GiB系统内存，但实际GPU、显存、CPU、RAM、SSD、驱动、CUDA都不固定。必须实时采集，禁止把5090或任何历史配置当作本轮事实。
2. 记录host-visible和container-effective资源，至少包括：date、uname、lscpu、nproc、free、/proc/meminfo、cgroup v1/v2 CPU与memory限制、lsblk、df、mount、nvidia-smi完整查询、Python/Torch/vLLM/LMCache版本、模型ID/path/revision。
3. 选择真实NVMe/数据盘作为工件和SSD gate路径，写清文件系统、可用空间和是否可能受page cache影响。不要把系统盘或仓库目录默认当成NVMe。
4. 只终止本runner登记且PID/创建时间/仓库归属匹配的进程组。禁止全局pkill、killall、`fuser -k /dev/nvidia*`或杀其他人的任务。
5. 测试前检查端口、GPU进程、`tmp/saver_owned_servers.json`；发现非本任务进程占用时换端口或等待，不得清场。
6. 不记录或提交密码、token、私有凭据、大日志、模型权重和私有绝对路径细节。报告可以写工件根目录，但不要复制大型原始输出进Git。

四、已知历史问题，必须重新核验

1. 旧AutoDL报告曾错误写“load_count=0”；原始SAVER-first实际是load_count=7、external_hit_tokens=112但exact_match=false。
2. 旧native和apc基线语义相同；新runner已把native-no-cache与apc分离。本轮不跑正式基线，只确认命令配置没有回归。
3. 旧WSL“Qwen3-1.7B 18/18”实际由wrapper加载默认Qwen3-0.6B。必须从server.log确认EngineCore实际模型，不能只看single_result.json标签。
4. 新代码把MLT改为所有平台默认关闭。没有`--enable-mlt`的safe fallback结果中，command.json不得出现MLT开启字段。
5. 新代码用服务日志的实际num_gpu_blocks动态生成压力。必须记录runtime_capability.json中的值，不得继续使用固定20/24/16/12 filler上限。
6. WSL已在dirty工作树上连续三轮跑通三级链路，但这不替代本轮原生Linux最终提交证据。

五、工件布局

在仓库外建立唯一RUN_ROOT，例如：

/root/autodl-tmp/proj21-artifacts/data-gates-YYYYMMDD-HHMMSS-<shortcommit>/

其中至少包含：

- preflight/：环境、Git、依赖、GPU/磁盘/进程状态；
- unit/：pytest和compileall完整输出；
- ssd-gate/：SSD微门禁JSON和命令；
- cpu-smoke-r1..r3/：safe fallback CPU smoke；
- tier-r1..r3/：safe fallback三级链路；
- mlt-r1..r3/：仅在前述门禁全过后执行；
- SUMMARY.md或SUMMARY.json：你生成的逐门禁结论；
- 每个runner目录自己的MANIFEST.sha256。

不要覆盖旧目录，不要resume旧结果充当本轮结果。每个run使用不同端口和output-dir。

六、执行顺序

Gate 0：预检和干净提交

1. 记录目标commit、branch来源、`git status --porcelain`、`git diff --quiet`结果。
2. 确认AGENTS.md和CLAUDE.md内容一致。
3. 确认模型实际存在且可离线读取；记录模型revision。使用仓库外HF_HOME，不创建仓库内symlink。
4. 记录环境和当前进程/GPU/端口状态。

Gate 0通过条件：detached worktree干净、commit明确、模型可读、没有会被误杀的冲突进程。

Gate 1：静态和单元回归

运行并保留完整输出：

python -m compileall -q src tests/test_saver
python -m pytest tests/test_saver -q

预期当前基线为175 passed；若数量变化，以实际commit为准并解释。失败时停止真实模型门禁，先报告失败测试、traceback和可能影响，不准修源码。

Gate 2：SSD设备微门禁

先查看`python src/runtime/saver_ssd_gate.py --help`，再在实际数据盘运行。示例仅供按实际路径调整：

python src/runtime/saver_ssd_gate.py \
  --test-file <RUN_ROOT>/ssd-gate/saver-io.bin \
  --output <RUN_ROOT>/ssd-gate/result.json \
  --repeat 1000 --block-size 262144 --chunk-size 4194304

报告随机读分位数、顺序吞吐、文件系统、page cache限制和命令。没有真实single-token decode基线时，不得声称SSD优于重算。

Gate 3：safe fallback CPU外部恢复

不要加`--enable-mlt`，不要加`--wsl`。根据实际模型路径填写`--model`/`--model-path`。先执行一次，核对后再重复到三次：

SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-v2 \
  --model Qwen/Qwen3-4B \
  --model-path <实际模型路径或省略> \
  --output-dir <RUN_ROOT>/cpu-smoke-r1 \
  --port <独立端口>

每轮必须检查：

- config.metrics_git_commit等于目标commit，metrics_git_dirty=false；
- server.log中的实际model、architecture、served name与报告一致；
- 4/4或该commit定义的全部请求成功，num_errors=0，exact_match=true；
- load_count>0、load_hit_count=load_count、external_hit_tokens>0；
- external_lookup_positive、metadata enqueued/received均与真实load一致；
- command.json中MLT未开启；
- MANIFEST.sha256逐项校验通过；
- runner退出后登记表无本run，进程组已清理。

任何一轮错误输出、正lookup但load miss、dirty commit、模型不一致或manifest失败，本Gate即FAIL，停止后续MLT。

Gate 4：safe fallback三级链路，连续三轮

先从上一轮server.log/runtime_capability.json读取实际num_gpu_blocks。使用`tier_stress`，根据实际KV容量校准`gpu_memory_utilization`、context和CPU容量。不要为了得到demote/promote而把gpu utilization降到vLLM无法启动的值；CPU pool应足够保存少量完整block但小到会产生SSD压力。每次参数调整及理由都写入报告。

示例起点，不是固定配置：

SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --workload tier_stress --connector-mode saver-v2 \
  --model Qwen/Qwen3-4B \
  --model-path <实际模型路径或省略> \
  --context-len 1024 \
  --gpu-memory-utilization 0.65 \
  --lmcache-cpu-gb 0.032 \
  --output-dir <RUN_ROOT>/tier-r1 \
  --port <独立端口>

先做最多两次明确标为calibration的运行；校准后锁定全部参数，正式功能门禁连续跑三轮，不得挑选性删除失败轮次。

每轮通过条件：

- 全部请求成功、num_errors=0、exact_match=true；
- load_count>0、load_hit_count=load_count、external_hit_tokens>0；
- demote_count>0且promote_count>0；
- single_result.system.ssd_write_bytes>0且ssd_read_bytes>0；
- SSD写、读、promote和external hit属于同一个run_id；
- command.json未启用MLT；
- 实际模型、num_gpu_blocks、num_fillers、CPU/SSD容量可追溯；
- manifest全部通过，退出无残留。

三轮中任一轮不满足即不得写“三级链路稳定通过”。保留失败工件，写最小根因范围：数据保存、容量触发、SSD写、scheduler预提升、worker copy、指标归属或runner问题。

Gate 5：原生Linux MLT正确性门禁，严格条件执行

只有Gate 1、3、4全部通过后才能执行。此Gate不是收益消融，不比较倍率，只判断MLT能否正确恢复。使用CPU smoke的同一参数，仅增加`--enable-mlt`，连续三轮：

SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-v2 --enable-mlt \
  --model Qwen/Qwen3-4B \
  --model-path <实际模型路径或省略> \
  --output-dir <RUN_ROOT>/mlt-r1 \
  --port <独立端口>

必须核对command.json确实同时开启H2D和D2H MLT，且每轮全部成功、exact match、load hit和external tokens非零。任一轮hang、CUDA错误、copy数量不足、exact mismatch或load miss，立即终止后续MLT轮次，安全清理本run进程，标记MLT_FAIL并保留完整server.log。不得自动改源码，不得用safe fallback结果冒充MLT通过。

Gate 6：不执行的内容

本轮明确不执行：native/APC/LMCache/SAVER正式性能矩阵、Ghost/FTRL收益、admission消融、force-eviction消融、压缩矩阵、上下文sweep、多模型扩展、PPT图表。不要自行“多做一点”。

七、报告要求

创建`docs/analysis/YYYY-MM-DD-autodl-data-gates.md`，至少包含：

1. 执行摘要：每个Gate的PASS/FAIL/INCOMPLETE，不超过一页；
2. commit和clean/dirty状态；
3. 实际硬件、有效容器资源、软件、模型/revision和数据盘；
4. 每条完整命令、输出目录、run_id和manifest状态；
5. CPU smoke三轮逐轮表；
6. tier calibration记录和锁定参数；
7. tier正式三轮逐轮表：请求数、exact、load/hit/tokens、demote/promote、SSD读写、错误；
8. MLT三轮或被跳过的明确原因；
9. 绝对时延/吞吐只作为诊断值列出，不计算或宣称收益；
10. 所有失败、超时、重试、参数变化和残留清理；
11. 根因判断必须分为“日志直接证明”“源码推断”“待Codex复核”，不得把猜测写成事实；
12. 项目现状决策：DATA_GATE_PASS、DATA_GATE_FAIL或INCOMPLETE，以及下一步建议。

创建`handoff/gzy/YYYY-MM-DD-autodl-data-gates.md`，只写范围、commit、关键结论、命令/工件入口、证据限制、风险和下一步；不要复制整份报告。更新`handoff/gzy/README.md`索引。

报告中不得使用“正式性能基线”“生产级三级存储已完成”“MLT有X倍收益”“策略有效”等表述，除非本轮任务和证据明确支持；本轮默认不支持这些结论。

八、提交和最终回复

1. 写报告前再次确认源码没有变化；若有任何非报告tracked变化，停止并说明来源，不得提交。
2. 只stage两份新报告和一行handoff索引，运行`git diff --cached --check`。
3. 提交信息使用：`test: record AutoDL data-gate evidence`。
4. 推送前`git fetch origin gzy`并确认测试目标commit仍是origin/gzy祖先；只执行普通`git push origin HEAD:gzy`。
5. 最终回复必须列出：报告提交ID、各Gate状态、工件根目录、最关键异常、是否推送成功。不要只说“测试通过”。

遇到问题时的总原则：保留证据，缩小问题，不改源码，不建分支，不跳门禁，不编造结论。
```
