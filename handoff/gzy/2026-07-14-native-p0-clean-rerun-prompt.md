# 云端DeepSeek Agent：clean原生P0复验任务书

对话只需用短提示词触发本文件。除命令、路径、标识符和原始报错外，全部使用中文思考、记录和汇报。目标是取得可审计的clean功能证据，不是尽量把结果写成通过。

## 一、必须先纠正的理解

1. vLLM内容block hash不依赖物理GPU block ID。上轮`run1 store=189`、`run2 reused=112`、`run2 new store=200`、最终文件`389`表示run2复用后又持久化其他逻辑块，不是hash非确定性。
2. 不再要求run2文件数不增长。新门禁用提交点`ssd_store_published`、`completed_key_ids`、`skipped_existing_key_ids`、`ssd_evict_complete`顺序重放并对账集合，再核对SQLite索引与物理文件。
3. 上轮MLT auto/on的功能结果可信：BF16 logical dtype、canonical int8 byte page、`effective=mlt`、D2H/H2D事件和exact均成立。但所有run为`metrics_git_dirty=true`，不能称为正式clean证据。
4. `auto`和`on`资格通过后使用同一MLT handler；单次`on`更慢不能归因于strict gate同步。
5. 现在仍不跑正式性能、策略、压缩、消融、多GPU或长矩阵。先完成持久化/corruption和clean MLT P0。

## 二、仓库与安全

- 仓库：`/root/proj21`；唯一目标分支：`gzy`。
- 禁止新建/重命名分支，禁止merge、reset、clean、stash、force-push，禁止修改vLLM/LMCache/torch/CUDA源码。
- 禁止全局杀进程。只处理runner登记且PID、创建时间、仓库归属完全匹配的进程组。
- `src/integration/vllm/offloading/`是受保护数据面。若真实测试暴露问题，先保存完整工件并给Codex最小复现和建议；未经明确指示不要改这些文件。
- 可以修复局部runner、测试和文档，但必须先保存失败工件，最窄验证后提交，再从新clean commit重跑原门禁。

开始执行：

```bash
cd /root/proj21
git status --short --branch
git branch --show-current
git rev-parse HEAD
git fetch origin gzy
git pull --ff-only origin gzy
git status --short --branch
```

必须位于`gzy`且fast-forward。任何未知修改都停止汇报，不得新建分支绕过。

## 三、先处理历史备份和clean身份

上轮`docs/analysis_old/`、`handoff_old/`是仓库内未跟踪历史备份，导致所有metrics dirty。它们必须**保留内容但移到仓库外**，不能删除或提交：

```bash
STAMP=$(date +%Y%m%d-%H%M%S)
ARCHIVE=/root/autodl-tmp/proj21-evidence/legacy-worktree-backups-$STAMP
mkdir -p "$ARCHIVE"
for d in docs/analysis_old handoff_old; do
  if test -e "$d"; then mv "$d" "$ARCHIVE"/; fi
done
find "$ARCHIVE" -type f -print0 | sort -z | xargs -0 -r sha256sum > "$ARCHIVE/MANIFEST.sha256"
git status --porcelain
```

最后一条必须完全无输出。若备份已由Codex移走，只记录仓库外位置，不重复操作。不要把归档复制回仓库。

## 四、完整阅读

按顺序阅读并在报告列出：`AGENTS.md`、`CLAUDE.md`、`README.md`、`docs/repository-layout.md`、`docs/design.md`、`docs/reproduction.md`、`docs/advanced_plan.md`、`docs/analysis/2026-07-14-native-revalidation.md`、`handoff/README.md`、`handoff/gzy/README.md`、`handoff/gzy/2026-07-14-persistence-gate-repair.md`、本任务书、两个实验指南、`experiments/run_persistence_gate.py`、`src/runtime/saver_bench.py`、`src/integration/vllm/offloading/`和对应测试。

重点理解主链路：`SAVEROffloadingSpec -> SharedOffloadRegion -> SAVERSSDSecondaryTier -> native/MLT handler`；正命中必须完成SSD到CPU再到worker GPU的物理恢复；`key_ids`是兼容字段，新门禁以提交点published和精确completed/skipped/evicted字段为准。

## 五、建立工件并动态采集环境

不要假定本次仍是4090。只保证资源不低于GPU性能级别4090、24GiB显存和90GiB内存；所有参数根据本次GPU、KV geometry和`num_gpu_blocks`校准。

```bash
STAMP=$(date +%Y%m%d-%H%M%S)
ROOT=/root/proj21/tmp/native-p0-clean-$STAMP
SSD=/root/autodl-tmp/saver-persistent-$STAMP
mkdir -p "$ROOT"
```

发现并验证本地模型snapshot，不猜路径。保存实际GPU name/UUID/显存、driver、PyTorch CUDA runtime、CPU affinity/cgroup、RAM cgroup、SSD/文件系统、内核、Python、torch/vLLM/LMCache版本、模型ID/revision、Git commit/dirty。每个run必须核对`metrics_git_dirty=false`、commit和model一致。

## 六、强制执行顺序

### 1. 单元测试

```bash
python -m pytest tests/test_saver -q 2>&1 | tee "$ROOT/01-unit.log"
```

当前预期为208 passed。失败先停止真实模型门禁。

### 2. clean off三级基线

用现有本地Qwen3-4B或经代码支持确认的同等级模型，从上轮参数开始校准，不机械照抄。原生Linux绝对不要加`--wsl`：

```bash
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --connector-mode saver-offload --workload tier_stress \
  --model Qwen/Qwen3-4B --model-path "$MODEL_4B" \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --output-len 4 \
  --lmcache-cpu-gb 0.25 --saver-ssd-gb 4 \
  --mlt-mode off --output-dir "$ROOT/02-tier-off"
```

必须同时满足0 errors、exact、demote/promote>0、SSD读写>0、external hit tokens>0、clean commit。

### 3. 三运行持久化与定点corruption

使用全新的`ROOT`子目录和`SSD`：

```bash
python experiments/run_persistence_gate.py \
  --model Qwen/Qwen3-4B --model-path "$MODEL_4B" \
  --output-root "$ROOT/03-persistence-gate" --ssd-root "$SSD" \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --output-len 4 \
  --cpu-gb 0.25 --ssd-gb 4
```

必须检查`persistence_gate.json`和`MANIFEST.sha256`。通过条件：三run exact；run2先物理load旧key再首次新物理store；reused key>0；external tokens>0；事件账本、最终SQLite索引和`.saver`文件数一致；无未驱逐旧key的重复物理发布；run3精确目标key出现`checksum_mismatch`并从索引失效、进入quarantine，同时请求仍exact。

若失败，脚本现在也应生成`status=failed`、完成阶段、异常、命令和manifest。不得删除失败目录；换新时间戳后才能重试。若失败目录缺少这些工件，先作为runner缺陷报告。

### 4. clean MLT auto/on功能复验

与off基线保持模型、压力、`--kv-cache-dtype bfloat16`一致，分别使用新目录和端口：

```bash
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --connector-mode saver-offload --workload tier_stress \
  --model Qwen/Qwen3-4B --model-path "$MODEL_4B" \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --output-len 4 \
  --lmcache-cpu-gb 0.25 --saver-ssd-gb 4 \
  --kv-cache-dtype bfloat16 --mlt-mode MODE \
  --output-dir "$ROOT/04-mlt-MODE"
```

`MODE`依次为`auto`、`on`。两者都必须`effective=mlt`、guard通过、D2H/H2D实际engine为MLT、exact、三级指标非零且dirty=false；`on`不得fallback。只报告绝对诊断值，不比较收益。

## 七、报告与提交

创建：

- `docs/analysis/2026-07-14-native-p0-clean-rerun.md`：完整报告；
- `handoff/gzy/2026-07-14-native-p0-clean-rerun.md`：简洁交接。

报告必须包含起止commit、逐run环境/命令/exit code、重试和修改、raw路径与manifest、事件级集合数字、三次exact/corruption证据、MLT requested/effective/guard/engine、成立与不成立结论。明确更正上轮错误归因，不得把`SAVER_LOAD_VERIFY=1`数据写成性能收益。

只提交报告、交接和确有证据的局部修复；大日志、SSD数据和归档不提交。提交前跑`git diff --check`和完整单测，确认仍在`gzy`，正常push到`origin/gzy`并核对本地/远端hash一致。禁止新建分支。

最终对话用中文给出：commit、每项门禁pass/fail、工件/manifest、是否修改代码、仍不能成立的结论、Codex下一步需要审查的问题。
