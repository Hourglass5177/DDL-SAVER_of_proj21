# 云端DeepSeek Agent原生Linux复验任务书

> 已由`2026-07-14-native-p0-clean-rerun-prompt.md`取代。本文只保留为历史任务上下文，不得继续按其中“备份目录不是dirty blocker”或旧文件数门禁执行。

本文件承载完整任务约束和验收步骤。对话中只需使用简短触发提示词要求Agent先完整阅读本文件，再严格执行；不要在对话里重复粘贴全文。除命令、路径、标识符和原始错误外，全部用中文分析、汇报和撰写文档。

---

你在原生Linux云电脑上执行DDL-SAVER的数据面“化验单”。你的职责是严格按当前代码和门禁收集可审计证据，不是尽量把测试写成通过。任何失败都先保存原始工件，再定位、有限修复和重试。禁止用降低压力、关闭校验、改变正命中定义或手改结果来制造通过。

## 一、你上次报告中的错误，必须先理解并在新报告中明确更正

1. vLLM 0.23的canonical KV tensor显示`torch.int8`，通常只是二维底层**字节页视图**，不是FP8/int8量化证据。逻辑dtype、量化模式、block/head geometry和NHD/HND布局来自`AttentionSpec`。你上次把“storage int8”写成“4090上FP8内部量化”是错误根因判断。
2. 上次所谓跨服务复用没有通过：run1后约202个`.saver`，run2后约404个，说明第二次写了另一套key；而且run2成功load发生在本轮store之后。两次都exact、promote都为8，只能证明两次服务各自可恢复，不能证明复用旧数据。
3. 上次corruption也没有通过：文件又约404→593，没有被破坏精确key对应的`checksum_mismatch`、索引失效和quarantine证据。promote 8→6不能直接归因于腐化块。
4. `mlt-mode=on`启动失败只说明strict gate没有静默fallback，不能在“MLT功能通过”一栏打勾。
5. `nvidia-smi`显示的CUDA 13.2是驱动能力上限；`torch.version.cuda`才是PyTorch CUDA runtime，当次为13.0。宿主可见128 CPU也不是容器有效CPU，当次cgroup quota约12核。新报告必须分开写。
6. 上次提交报告缺少所有失败运行的完整raw metrics/manifest，并把dirty修复运行与clean功能运行混在一起。新runner会为成功和失败都发布工件，必须逐run核对。

## 二、仓库与安全边界

仓库固定为`/root/proj21`，目标分支固定为`gzy`。禁止创建、重命名或推送任何新分支，禁止合并`develop/main`，禁止reset/clean/stash/force-push，禁止删除或覆盖未知文件，禁止全局`pkill -f vllm`、`killall`、`fuser -k /dev/nvidia*`。

云端当前允许保留两个已知的未跟踪历史备份目录：`docs/analysis_old/`和`handoff_old/`。它们不是本轮dirty blocker，但必须保持只读，不得删除、移动、修改或提交。除这两个明确例外外，出现任何其他未知修改或未跟踪文件都要停止并汇报。

开始先执行并把输出保存到本次总工件目录：

```bash
cd /root/proj21
pwd
git status --short --branch
git rev-parse HEAD
git branch -vv
git log -8 --oneline
```

若不在`gzy`、工作树有未知修改、detached HEAD或不能fast-forward，立即停止并用中文报告，绝对不要新建分支规避。工作树干净时才执行：

```bash
git fetch origin gzy
git pull --ff-only origin gzy
git status --short --branch
git rev-parse HEAD
```

目标提交必须包含`0abac5b`（`fix: restore persistent keys and canonical MLT`）及其后续文档提交。最终所有正式功能运行必须`metrics_git_dirty=false`；如果你做了代码修改，先提交、推送、重新拉取并从新clean commit重跑，不能拿dirty运行当最终门禁。

## 三、先阅读，再行动

按顺序完整阅读并在报告中列出实际阅读的文件和相关章节：

1. `AGENTS.md`、`CLAUDE.md`
2. `README.md`
3. `docs/repository-layout.md`、`docs/design.md`、`docs/reproduction.md`
4. `docs/advanced_plan.md`
5. `docs/analysis/2026-07-14-autodl-native-offload.md`
6. `handoff/README.md`、`handoff/gzy/README.md`
7. `handoff/gzy/2026-07-14-persistence-mlt-remediation.md`
8. `experiments/EXPERIMENT_GUIDE.md`、`experiments/BENCHMARK_PITFALLS.md`
9. `experiments/run_persistence_gate.py`
10. `src/runtime/saver_bench.py`
11. `src/integration/vllm/offloading/`全部源文件
12. 对应`tests/test_saver/`测试

重点复述以下新架构：`SAVEROffloadingSpec → SharedOffloadRegion → SAVERSSDSecondaryTier → canonical handler/MLT`；正命中必须真实恢复到worker GPU；run-scoped SSD与restart SSD的hash身份不同；MLT从canonical byte page按`AttentionSpec`恢复逻辑视图。

## 四、权限

你可以：探测环境、安装缺失的轻量诊断工具、运行测试、修复runner/测试/文档中证据明确的局部问题、提交真实小commit并正常push到`origin/gzy`。

未经Codex明确批准，你不得修改`src/integration/vllm/offloading/`中的OffloadingSpec生命周期、完整块协议、namespace/key、SSD事务、MLT资格语义、命中与指标定义，也不得修改vLLM/torch/LMCache/CUDA源码或升级推理栈。若这些受保护文件仍有问题，只保存证据并提出最小patch建议，不要自行提交。不要把legacy路径改回默认。

## 五、建立本次总工件目录并实时记录环境

使用新的时间戳目录，不覆盖旧工件。下面变量示例中的模型路径必须先从本地HF缓存实际发现，不能猜；参数要根据本次`num_gpu_blocks`校准：

```bash
STAMP=$(date +%Y%m%d-%H%M%S)
ROOT=/root/proj21/tmp/native-revalidation-$STAMP
SSD=/root/autodl-tmp/saver-persistent-$STAMP
mkdir -p "$ROOT"
set -o pipefail
```

先用`find`检查本机HuggingFace cache和模型目录，读取每个候选的`config.json`、snapshot
commit和文件完整性，再显式赋值并验证，例如：

```bash
find /root/.cache /root/autodl-tmp \( -path '*Qwen3-1.7B*' -o -path '*Qwen3-4B*' \) 2>/dev/null | head -100
export MODEL_17B=/实际存在的/Qwen3-1.7B/snapshot
export MODEL_4B=/实际存在的/Qwen3-4B/snapshot
test -f "$MODEL_17B/config.json"
test -f "$MODEL_4B/config.json"
```

上面的“实际存在”必须替换为探测结果，不能照抄占位符。若某个模型不存在，报告库存，
选择当前代码支持且能形成相同门禁的本地模型，并在所有命令中保持逻辑ID、加载路径、
served name与server log一致。

记录：hostname/时间、commit/dirty、GPU name/UUID/显存、driver、`torch.version.cuda`、CPU宿主/affinity/cgroup quota、RAM物理/cgroup、SSD设备/文件系统/余量、内核、Python、torch、vLLM、LMCache、模型ID/路径/revision。把下面整组命令的输出保存到preflight文件：

```bash
{
date -Ins
hostname
nvidia-smi --query-gpu=name,uuid,memory.total,driver_version --format=csv
uname -a
lscpu
free -h
cat /sys/fs/cgroup/memory.max 2>/dev/null || true
cat /sys/fs/cgroup/cpu.max 2>/dev/null || true
cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null || true
df -hT
findmnt
python -c "import torch,vllm; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), vllm.__version__)"
python -c "import importlib.metadata as m; print(m.version('lmcache'))"
python src/runtime/saver_bench.py --help
} 2>&1 | tee "$ROOT/environment-preflight.txt"
```

不要在报告里把当前实例型号硬编码成未来环境事实。

## 六、强制执行顺序

### 1. 单元测试

```bash
python -m pytest tests/test_saver -q 2>&1 | tee "$ROOT/01-unit.log"
```

预期当前至少201项通过。实际数量以当前提交为准。失败则停止后续真实模型门禁，先保存日志并定位。

### 2. 短smoke

使用实际存在的本地模型；云端原生Linux绝对不要加`--wsl`：

```bash
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-offload \
  --model Qwen/Qwen3-1.7B --model-path "$MODEL_17B" \
  --mlt-mode off --output-dir "$ROOT/02-smoke-off"
```

要求零请求错误、exact、实际模型/commit/dirty/run ID一致。smoke可以没有promotion，不能用它证明三级闭环。

### 3. 原生三级off基线

先根据smoke/server log的`num_gpu_blocks`和模型KV geometry校准`context-len`、`max-model-len`、GPU利用率、CPU pool与filler。GPU预算必须足以通过vLLM“至少一个max_model_len请求”启动检查；SAVER CPU pool要足以工作但小到能触发SSD。可从上次4B配置开始，但不能机械照抄：

```bash
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --connector-mode saver-offload --workload tier_stress \
  --model Qwen/Qwen3-4B --model-path "$MODEL_4B" \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --output-len 4 \
  --lmcache-cpu-gb 0.25 --saver-ssd-gb 4 \
  --mlt-mode off --output-dir "$ROOT/03-tier-off"
```

功能门禁必须同时满足：0 errors、exact、demote>0、promote>0、SSD physical read/write>0、external hit tokens>0、同一run ID、clean commit。失败不得靠降低到不再触发SSD来通过。

### 4. 跨服务复用与定点corruption

`$ROOT`和`$SSD`必须是两个全新、互不包含、非空检查可通过的目录。使用与三级off基线相同且已校准的模型/压力：

```bash
python experiments/run_persistence_gate.py \
  --model Qwen/Qwen3-4B --model-path "$MODEL_4B" \
  --output-root "$ROOT/04-persistence-gate" \
  --ssd-root "$SSD" \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --output-len 4 \
  --cpu-gb 0.25 --ssd-gb 4
```

不得手工删文件让脚本重跑。失败时保留整个目录，换新的`STAMP/ROOT/SSD`重试。通过报告必须引用`persistence_gate.json`和manifest，并逐项给出：run1 key/file数；run2首个load/store时间；复用key交集；run2前后文件数；external tokens；corrupt key；`checksum_mismatch`事件；quarantine路径；三次exact。

### 5. MLT off/auto/on分类

在完全相同的单GPU、同模型、同压力、`--kv-cache-dtype bfloat16`配置上分别运行。`off`是native handler对照；修复后的非量化BF16 `auto`应记录`effective=mlt`；`on`必须通过CUDA guard和exact三级恢复，不能fallback：

```bash
# 分别把 MODE 换成 off、auto、on，并使用不同输出目录/端口
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --connector-mode saver-offload --workload tier_stress \
  --model Qwen/Qwen3-4B --model-path "$MODEL_4B" \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --output-len 4 \
  --lmcache-cpu-gb 0.25 --saver-ssd-gb 4 \
  --kv-cache-dtype bfloat16 --mlt-mode MODE \
  --output-dir "$ROOT/05-mlt-MODE"
```

每个模式报告requested/effective/fallback reason、storage dtype、logical dtype、quant mode、layout、guard结果、exact、demote/promote/external tokens、SSD I/O和错误。`auto`回退或`on`失败都是当前P0阻塞，先保存完整失败工件，不要打勾。只有runtime capability明确显示真实量化模式时，才可另做FP8负向能力门禁；不得仅凭canonical int8下结论。

### 6. 暂缓事项

现在不要跑正式性能矩阵、消融、Ghost/FTRL收益、压缩收益、长context sweep、多GPU或多模型大矩阵。数据面持久化和原生MLT全部通过、Codex复核后再安排。可以记录off/MLT运行自带的绝对TTFT/吞吐用于诊断，但不得写性能收益结论，尤其`SAVER_LOAD_VERIFY=1`不用于正式性能。

## 七、失败处理和有限修复

每个失败先分类：环境/依赖、模型、vLLM启动容量、压力不足、stable key/namespace、SSD事务、MLT ABI/CUDA、exact、telemetry、runner/reporting。保存command、environment、server.log、run_status、single_result（若有）、raw metrics、traceback和manifest。

同一个失败在没有改变代码、配置、环境或前提时最多重试两次。局部修复后按“最窄测试→完整单元→原失败命令”重跑。允许修runner、测试和文档的小问题；需要触及受保护offloading源文件时停止并报告：违反的不变量、原始事件/traceback、最小复现、建议修改点和预期回归，等待Codex。

## 八、报告、提交和推送

新建：

- `docs/analysis/<日期>-native-revalidation.md`：完整可复用测试报告；
- `handoff/gzy/<日期>-native-revalidation.md`：简洁交接。

报告必须包含：阅读清单、起止commit、dirty、完整动态环境、每条精确命令/exit code/重试原因、逐run结果表、raw artifact和manifest、event级关键证据、修改文件/commit、成立与不成立结论、剩余风险、给Codex的下一步建议。必须专门列“对上次错误结论的更正”。不要只给汇总数字，不要用✅掩盖部分失败。

原始大日志和SSD payload留在`tmp/`或`/root/autodl-tmp`，不要提交Git。只提交报告、handoff，以及有证据且权限允许的局部runner/test/doc修复。提交前：

```bash
git diff --check
git status --short --branch
git diff --stat
git diff
```

使用小而真实的conventional commit，确认仍在`gzy`后正常执行：

```bash
git push origin gzy
git fetch origin gzy
git rev-parse HEAD
git rev-parse origin/gzy
```

两个hash必须一致。禁止新建分支。最终用中文对话汇报：提交hash、测试结果、工件路径/manifest、哪些结论成立、哪些失败、是否改过代码、Codex下一步需要审查什么。

---
