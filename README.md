# DDL-SAVER：面向AI推理负载的异构KVCache存储管理系统

**D**ata-**D**riven **L**ayered **S**cenario-**A**daptive **V**ersatile **E**viction,
**R**eloading & **R**eduction

DDL-SAVER是2026年全国大学生计算机系统能力大赛操作系统设计赛OS功能挑战赛道`proj21`参赛
项目，面向显存受限的AI推理负载，在不修改vLLM源码的前提下管理GPU、CPU和SSD三级KVCache。

**队伍：** MustSaveDDL，华中科技大学
**成员：** 高致远、沈茜琳、李金轩

当前代码能力、证据边界、唯一任务和停止条件统一以
[当前状态](docs/current-status.md)为准。README不维护动态HEAD、dirty状态、测试数字或当前
任务，避免静态介绍覆盖后续代码与原始工件事实；提交绑定的历史能力只作稳定证据导航。

## 1. 项目目标

大模型推理中的KVCache随上下文和并发增长。GPU-only缓存速度快但容量有限；CPU和SSD可以
扩大可复用工作集，却会引入迁移、内存、I/O和调度开销。DDL-SAVER不追求每个孤立指标都
领先，而是在相同资源、trace、正确性和SLO合同下实现：

- 低压力时不显著弱于合理基线；
- 长上下文、高压力和低显存时扩大可复用工作集；
- 通过在线学习适应热点迁移、会话回访、工具分支和多租户干扰；
- 在收益不足时有界跳过SSD backing或回退安全传输路径；
- 直接报告比赛要求的四项指标及系统开销，而非用原始日志暗示收益。

最终对比对象为DDL-SAVER、LMCache-cpu、vLLM APC和显式关闭APC的native vLLM。APC是
GPU-only工作集基线，native是无复用吞吐基线；不同存储能力必须分项解释，不能只比较单一
TTFT。

## 2. 当前架构

```text
vLLM Scheduler / PagedAttention
        |
        | built-in OffloadingConnector
        v
SAVEROffloadingSpec
  ├─ SharedOffloadRegion       canonical完整KV block的CPU primary
  ├─ SAVERSSDSecondaryTier     完整块SSD backing、checksum与恢复
  ├─ PromotionManager          prefix预留、shared flight与有界fail-open
  ├─ MLTHandler                能力/正确性/相对性能门禁后的GPU传输
  ├─ PolicyAdapter             PolicySignals -> SAVERDecision
  └─ run-scoped telemetry      物理命中、迁移、资源和失败归属
        |
        v
Ghost追踪 + 在线乘法权重 / 确定性LRU
```

### 数据面

- GPU和CPU主生命周期由vLLM公开Offloading接口拥有。
- SAVER自主实现完整块SSD次层、命名空间、事务、promotion、策略适配和遥测。
- SSD `run`模式用于当前服务内性能路径，`restart`模式用于跨服务持久化与损坏恢复。
- 正命中要求完整payload真实恢复到GPU；catalog、策略事件和APC `cached_tokens`都不够。
- request/prefix级准入、真实重算成本、prefix容量预留、有界owner、后台写预算和
  promotion/read优先用于控制I/O放大与前台阻塞。

### 策略面

策略只通过[策略合同](docs/policy-contract.md)接收只读`PolicySignals`并返回
`SAVERDecision`。它不直接修改payload、SSD索引、引用计数或异步任务状态。当前算法可准确
称为“Ghost引导的负熵正则乘法权重更新”；历史类名和指标仍含`FTRL`，但不能据此夸大为已经
证明的完整FTRL-Proximal收益。

生产在线学习链已在原生配对中真实活动，但尚未证明原生goodput收益。独立analysis-only
`policy-workload.v1`的8点逻辑Fast已证明Ghost证据门控chain策略相对LRU连续prefix增加
`10.387555 pp`且八点无退化，当前为Candidate Go；它尚未接入生产adapter，也不能冒充原生
有效上下文或吞吐。当前结论和停止条件见[当前状态](docs/current-status.md)。

### 传输与压缩

主路径在`src/integration/vllm/offloading/mlt_handler.py`选择性调用已安装LMCache的公开
`multi_layer_kv_transfer`。`auto`必须通过能力、正确性和相对native性能门禁；慢时回退
native是正确行为，不能报告为MLT。native handler fallback也不等于多GPU/TP/PP已获支持。

在线服务当前只有`identity-v1` codec。`src/saver/compression/`中的量化与质量工具仍为离线
算法，尚无在线压缩或收益结论。

## 3. 创新点与工程边界

- 在vLLM canonical生命周期上实现CPU-SSD完整块事务与GPU-CPU-SSD-CPU-GPU恢复。
- 以真实owner、复用、完整性、容量压力和实测成本驱动在线准入、保护与迁移建议。
- prefix级原子决策、容量预留、shared flight、有界fail-open和后台I/O预算。
- `run`/`restart`双SSD语义、checksum进入namespace/header、staged all-or-nothing load。
- MLT/native显式能力和性能门禁，而不是静默宣称某个快路径生效。
- 面向比赛的物理指标、SLO goodput、有效工作集容量、系统开销和证据完整性合同。

旧`SAVERConnector`、`SAVERConnectorV2`、独立catalog/payload/storage第二套数据面已经退休，
不得为了兼容或诊断重新引入。历史演进见[阶段报告](docs/progress/README.md)。

## 4. 当前证据边界

原生证据绑定不同代码提交：

| 能力 | 提交 | 当前结论 |
|---|---|---|
| short-write、queue saturation、native-copy三级恢复、MLT分类/严格功能 | `f5c3ea7` | 通过；`auto`当次因1.527倍慢而回退native |
| promotion固定约30秒等待修复 | `7b2dcd3`，含`a30b155` | 480/480；queue p95 1.198 ms；物理三级恢复保留 |
| online/LRU配对入口 | `c0c57ce` | 合同通过；物理结果相同，未证明在线收益 |
| v3、persistence、shared/partial与MLT合并资格 | `db87c70` | Qwen3-4B单GPU最小资格通过；一次策略校准有物理分叉但无收益结论 |
| 正式point同边界正确性门禁 | `ec027e9` | 缺失、失败或错误证据立即停止；producer随后在`c947811`闭合 |
| per-request same-boundary正确性 | `c947811` | 两个固定pair的真实SSD→GPU链、逐请求归属和输出一致性通过；不是性能结论 |
| 策略合并态低压力诊断 | `6e23d96` | online/LRU总恢复相同但来源构成不同，online端点更差；No-Go |
| 逐request/source与ghost-clock合同 | `db4ba68` | 本地132项聚焦、199项收集及静态/独立审计通过；云端A/B未运行 |
| 策略回放Stage 0 | `72a8230` | 策略隔离访问流、CPU回放、raw source对账和decision→applied闭合 |
| 策略回放Stage 1 | `b796456` | 连续prefix/net、heldout、离线adapter及native snapshot/reference合同代码闭合；尚无完整current-SAVER snapshot工件 |
| ARC-LRU v2与四策略校准 | `10abfc6`、实验代码`02831a5` | bounded命中微升但净节省低LRU 6.682%；calibration No-Go，无原生A/B |

单元测试不能证明真实三级恢复、持久性或性能收益。精确验证数字、提交和工件见
[当前状态](docs/current-status.md)及
[当前analysis](docs/analysis/README.md)。

当前不能成立的结论：

- 正式KV命中率、平均访问延迟、有效上下文扩展或吞吐增幅；
- 在线策略稳定优于LRU；
- 默认MLT性能收益；
- 在线压缩收益；
- 多模型、多GPU/TP/PP、多KV group通用性；
- 真实crash、NVMe长压或最终比赛矩阵。

## 5. 四项指标与系统开销

正式runner必须为SAVER及所有基线直接输出：

1. **KV缓存命中率**：物理恢复token / 合格请求token；SAVER和APC分开计数。
2. **平均访问延迟**：TTFT/E2E及GPU→CPU、CPU→SSD、SSD→CPU、CPU→GPU的
   count/mean/p50/p95/p99；无样本为`N/A`。
3. **有效上下文长度扩展倍数**：固定单请求长度和资源，循环验证完整唯一prefix工作集；
   指数扩张、二分边界、重复确认，以APC为GPU-only分母。
4. **吞吐率提升幅度**：固定物化trace和Poisson到达，在零错误、输出正确、TTFT/E2E SLO
   下搜索最大可持续goodput；无同配置baseline时比例为`N/A`。

同时记录进程树CPU core-seconds/配额、RSS、GPU显存与可用的进程利用率、进程I/O、SSD
物理读写、迁移尾延迟和采样器开销。最终评价按上下文长度、压力和资源档位分层，既不能
以单一低压TTFT否定容量收益，也不能用容量掩盖不可接受的低压退化。

## 6. Workload状态

runner保留带manifest、SHA256、tokenizer/LCP、arrival、phase、tenant、逐请求digest和资源
归属的v2兼容合同；旧v2的480请求六场景仍共享同构A→B→A，只作历史连通性候选。

trace v3把RAG、多轮对话、Agent、代码扫描、多租户和冷热迁移实现为六个不同状态机，并保存
层级prefix lineage、逐请求逻辑eligible LCP来源、working-set epoch和分段arrival。它已用
真实Qwen3-4B tokenizer/KV geometry完成物化和最小原生资格，但顺序平衡、多seed、SLO边界及
正式性能资格尚未完成。历史trace和策略诊断只作为机制证据，不能冒充正式性能trace。

## 7. 快速开始

### 安装

```bash
conda create -n proj21-vllm python=3.12 -y
conda activate proj21-vllm
conda install -c conda-forge cmake ninja -y
python -m pip install -U pip uv
uv pip install vllm==0.23.0 --torch-backend=auto
uv pip install lmcache==0.4.7
uv pip install -r requirements.txt
```

不要手工预装PyTorch；由vLLM的backend选择解析匹配的构建。vLLM/LMCache版本由
`requirements-inference.txt`固定，但不硬编码单台云机硬件或模型绝对路径。云环境能力下限
为GPU性能不低于RTX 4090级别、显存不少于24 GiB、有效内存不少于90 GiB；每次运行必须
实时记录实际GPU、驱动、CUDA、PyTorch、vLLM、LMCache、模型revision、cgroup和SSD文件系统。

### 单元测试

```bash
python -m pytest tests/test_saver -q
```

### WSL smoke

```bash
/usr/lib/wsl/lib/nvidia-smi
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-offload --wsl \
  --model Qwen/Qwen3-1.7B
```

### 原生Linux smoke

```bash
python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-offload \
  --model Qwen/Qwen3-4B \
  --model-path /path/to/local/Qwen3-4B
```

smoke只证明启动和基本正确性。三级恢复必须使用压力workload并添加
`--require-offload-roundtrip`；MLT双向恢复使用`--require-mlt-roundtrip`。完整操作见
[复现说明](docs/reproduction.md)。

## 8. 开发顺序

项目采用Fast/Candidate/Release三级工作流。日常Fast迭代只读取本地协作规范、动态状态和
受影响模块，运行最小高信息量检查；固定点出现预设收益后才升级Candidate并重复A/B及补
受影响状态机门禁；最终候选或对外结论才执行Release全套验证。工作流减少无关工程核验，
不降低输出正确、真实GPU命中、公平A/B、最小provenance及操作安全五项底线。

当前证据冻结，未经[当前状态](docs/current-status.md)记录的新性能冲刺Go不运行固定点；
heldout、原生策略A/B、goodput、容量搜索、完整消融或最终矩阵仍需分别书面Go。下一策略候选
仍按`calibration -> heldout -> native reference -> 非默认原生A/B`逐级准入；稳定分工和完成
定义见[高级计划](docs/advanced_plan.md)。

## 9. 仓库导航

| 路径 | 用途 |
|---|---|
| `src/integration/vllm/offloading/` | 唯一主数据面、SSD tier、promotion、MLT、策略适配和指标 |
| `src/saver/runtime/` | 主路径共享的admission与policy engine |
| `src/saver/engine/`、`src/saver/scoring/` | eviction、Ghost和在线权重 |
| `src/saver/dataplane/` | 可选窄C++主机页快路径 |
| `src/saver/storage/` | 共享`Tier`抽象；不是第二套GPU/CPU/SSD主数据面 |
| `src/saver/compression/` | 尚未在线接入的量化与质量工具 |
| `src/runtime/` | benchmark、trace、指标和主要功能runner |
| `experiments/` | 实验编排、指南、排障和物化trace入口 |
| `tests/test_saver/` | 主线测试 |
| `docs/current-status.md` | 唯一动态状态入口 |
| `docs/progress/` | 稳定阶段报告索引 |
| `handoff/gzy/` | 长时间中断、云端连续run或里程碑使用的当前交接 |

完整维护边界见[仓库目录说明](docs/repository-layout.md)。

## 10. 文档与披露

- [当前状态](docs/current-status.md)
- [系统设计](docs/design.md)
- [复现说明](docs/reproduction.md)
- [高级计划](docs/advanced_plan.md)
- [实验指南](experiments/EXPERIMENT_GUIDE.md)
- [策略回放v1合同](docs/policy-replay-contract.md)
- [Workload / Policy接口](docs/workload-policy-interface.md)
- [分析与证据索引](docs/analysis/README.md)
- [最新逻辑Candidate报告](docs/analysis/2026-08-06-ghost-chain-survival-evidence-gated-takeover.md)
- [历史LRU/ARC校准报告](docs/analysis/2026-08-03-policy-calibration-lru-arc-v2-belady.md)
- [排障手册](experiments/BENCHMARK_PITFALLS.md)
- [AI辅助披露](docs/ai-usage/README.md)
- [第三方与参考资料](docs/references/README.md)

演示视频资料：

```text
通过网盘分享的文件：OS赛-功能赛-Proj21-MustSaveDDL-demo展示资料
链接：https://pan.baidu.com/s/1458Wuj552X5El_OrmthtLw?pwd=j6yt
提取码：j6yt
```

比赛材料中的架构、实验、AI使用和第三方归属由三名成员共同复核。任何性能结论必须绑定
commit、环境、命令、物化trace、原始工件、正确性、资源证据和明确局限。
