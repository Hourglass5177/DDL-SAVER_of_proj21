# 原生策略闭环与 SSD 故障门禁报告

## 1. 结论

提交 `60426bc` 已在 clean 原生 Linux、单卡、Qwen3-4B、BF16 逻辑 KV 布局下完成以下功能验证：

1. `mlt-mode=auto` 通过严格双向门禁，GPU->CPU、CPU->SSD、SSD->CPU、CPU->GPU 和 exact external recovery 同时成立。
2. `multi_round` 真实执行策略 decision、物理 eviction、Ghost 命中和 FTRL 更新；访问、复用、完整性、recency、依赖、tier residency/pressure 等信号均进入 run-scoped 工件。
3. `enospc_before_write`、`error_after_publish`、`cancel_before_load_commit` 三个默认关闭的单次故障 hook 均在真实服务中触发，并保持完整块计数、失败归因和最终输出正确。
4. 策略异常 fallback 为 0；未知 APC token 和 recompute cost 保持 unavailable，没有被伪造为数值 0。

这组结果证明当前单卡主路径的数据合同、策略反馈闭环和三种定点 SSD 故障语义可运行。它不证明策略性能收益、多模型、多 KV group、多 GPU/TP/PP、并发共享特征或完整 NVMe 故障覆盖。

## 2. 被测版本与环境

除特别说明的 off strict 运行外，工件均绑定 commit `60426bca04f95a90eb0eedaa3480254754f0f860`，`metrics_git_dirty=false`。测试前原生环境运行：

```bash
/root/miniconda3/envs/proj21-vllm/bin/python -m pytest tests/test_saver -q
```

结果为 `232 passed`。

该次工件实时记录的环境为：Linux kernel 5.15.0-89、12 个 cgroup CPU quota、90 GiB cgroup memory limit、RTX 4090 24564 MiB、driver 595.58.03、PyTorch 2.11.0+cu130、CUDA runtime 13.0、vLLM 0.23.0、LMCache 0.4.7。以上仅是本次运行事实，不是后续云实例的硬编码配置。

统一功能参数为 Qwen3-4B 本地 snapshot、`context_len=2048`、`max_model_len=4608`、`gpu_memory_utilization=0.40`、CPU tier 0.25 GiB、SSD tier 4 GiB、`kv_cache_dtype=bfloat16`、`SAVER_LOAD_VERIFY=1`。该配置用于强制观察路径，不用于正式性能结论。

## 3. 正常路径结果

### 3.1 off strict 三级闭环

基于提交 `e92685f` 的 clean 运行 `tmp/native-policy-off-e92685f/` 使用 `tier_stress` 和 `--require-offload-roundtrip`：

| 指标 | 结果 |
|---|---:|
| 请求与正确性 | 17/17，exact |
| GPU->CPU | 190 blocks，native |
| CPU->GPU | 8 blocks，native |
| CPU->SSD / SSD->CPU | 190 / 7 blocks |
| external hit tokens | 128 |
| 物理 SSD I/O | 读写均非零 |
| eviction / Ghost / FTRL | 84 / 7 / 7 |
| policy fallback | 0 |

该提交之后到 `60426bc` 的修改只修正请求结束时复用/访问特征的最终发布；最终提交上的 off 功能路径又被下面三个故障运行覆盖，但未重复把一次带门禁的 off 运行伪装成性能重复实验。

### 3.2 auto MLT strict 闭环

工件：`tmp/native-policy-auto-60426bc/`

代表命令：

```bash
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --connector-mode saver-offload --workload tier_stress \
  --model Qwen/Qwen3-4B --model-path <本次本地snapshot> \
  --context-len 2048 --max-model-len 4608 \
  --gpu-memory-utilization 0.40 --output-len 4 \
  --lmcache-cpu-gb 0.25 --saver-ssd-gb 4 \
  --kv-cache-dtype bfloat16 --mlt-mode auto \
  --require-mlt-roundtrip \
  --output-dir tmp/native-policy-auto-60426bc
```

结果：17/17 exact；`mlt_effective=mlt`；GPU->CPU 202 blocks、CPU->GPU 8 blocks，二者 effective engine 都是 MLT；SSD demote/promote 为 202/8，external hit tokens 为 128，SSD 读写非零；严格门禁全部通过。发生 97 次物理 eviction、8 次 Ghost hit 和 8 次 FTRL update，没有策略 fallback。

这证明 canonical MLT adapter 在该环境和布局下可用，不证明 MLT 相对 native handler 的收益。

### 3.3 multi_round 策略闭环

工件：`tmp/native-policy-multiround-60426bc/`

结果：84/84 请求成功，warmup/recovery exact；GPU->CPU 1143 blocks、CPU->GPU 969 blocks、SSD demote/promote 1047/1102、external hit tokens 15504。策略执行 4864 次 store 接纳和 1185 次 load 接纳，2132 次物理 eviction、712 次 Ghost hit、712 次 FTRL update，fallback 为 0。

关键特征采样如下：

| 信号 | available / total | nonzero | 解释 |
|---|---:|---:|---|
| access count | 80878 / 80878 | 38742 | 真实 ready/touch 后更新 |
| reuse count | 80878 / 80878 | 38602 | 真实重复访问/恢复后更新 |
| request complete | 80878 / 80878 | 73853 | request-finished 生命周期已接通 |
| recency steps | 80878 / 80878 | 76065 | 使用 scheduler 同一时钟 |
| dependent count | 80878 / 80878 | 80305 | 来自逻辑位置依赖 |
| CPU/SSD resident | 80878 / 80878 | 69449 / 69803 | 来自真实 tier 状态 |
| load cost | 78753 / 80878 | 78753 | SSD load latency EWMA |
| shared prefix degree | 80878 / 80878 | 0 | 本次顺序 workload 不构成并发共享证据 |
| ref count | 80878 / 80878 | 0 | 只对 ref=0 的合法 eviction candidate 评分 |
| APC tokens / recompute cost | 0 / 80878 | 0 | 当前无可信来源，明确 unavailable |

因此，历史“八维中有维度一直为 0”的问题不能再笼统表述为链路未接通：complete、recency、access 和 reuse 已有原生非零证据；shared 仍缺真实并发 workload，ref=0 是候选前置条件，APC/recompute 是尚未接入的扩展信号。固定 16-token 完整块下 `token_count` 恒定，也不应被包装成有区分力的特征。

## 4. SSD 故障门禁

三个运行均在 `60426bc`、`tier_stress`、`mlt-mode=off` 下使用独立 run/SSD 目录。故障 hook 为单次触发，默认关闭。

### 4.1 load commit 前取消

工件：`tmp/native-policy-cancel-60426bc/`

首次 7-block load 事件为 `failure_code=canceled`、`completed_blocks=0`、`completed_bytes=0`，证明 staged payload 未部分提交到 CPU。随后同组 7 块正常重试并完成；最终 17/17 exact、SSD demote/promote 190/7、external hit tokens 128。

### 4.2 写入前 ENOSPC

工件：`tmp/native-policy-enospc-60426bc/`

首次 8-block store job 中，一个目标块在写入前返回 `failure_code=enospc`；事件只记录 7 个 completed blocks 和对应 bytes，失败块未进入 completed 集合。完整块按块原子发布，其余块无需因单块 ENOSPC 被回滚。服务继续运行，最终 17/17 exact，并完成 202 次 demote、2 次 promote 和 32 external hit tokens。

### 4.3 payload 发布后、索引提交前错误

工件：`tmp/native-policy-publish-60426bc/`

首次 8-block store job 对指定 key 返回 `failure_code=after_publish`，事件只计 7 个 completed blocks；该 key 没有被误记为完成。后续重试发现并对账该已发布 payload，同一 key 出现在成功 completed 集合；最终 17/17 exact，并完成 202 次 demote、2 次 promote 和 32 external hit tokens。

单元测试另外覆盖 restart reconciliation 和 staged load 不部分写入。当前 hook 尚不等同于真实设备 short-write、进程 SIGKILL、整盘只读、queue saturation 或长时 NVMe 压力。

## 5. 当前可交付边界

当前数据层足以让策略开发者基于 `docs/policy-contract.md` 开展 admission、load、replacement、Ghost/FTRL 和确定性基线工作，且无需直接修改 payload、索引、ref count 或 vLLM 生命周期。数据层仍不是“所有问题彻底结束”：

1. 补充真实并发共享 workload，使 `shared_prefix_degree` 在服务工件中可验证。
2. 为 APC coverage 和 recompute cost 定义可信、低开销的数据源；接入前继续使用 unavailable。
3. 扩大到非 Qwen、多 KV group、多 GPU/TP/PP 和不同 MLT layout 的兼容矩阵。
4. 增加真实进程 crash/restart、short-write、queue saturation 和长时 SSD 压力门禁。
5. 在关闭 `SAVER_LOAD_VERIFY` 后，才执行有重复、有强基线、分 context/pressure 的正式策略与 MLT 性能矩阵。

## 6. 下一步责任顺序

1. **gzy**：冻结并审核数据/策略合同，补并发共享和成本信号来源的架构方案，维护多拓扑与故障门禁；不直接替 ljx 优化策略目标函数。
2. **ljx**：只通过合同实现 LRU/ARC/GDSF、admission/load/placement 和 Ghost/FTRL 改进，先补纯策略单测与解释性指标，再进入真实矩阵。
3. **sql**：在稳定完整块 SSD 边界实现冷层在线压缩与 codec 工件；不得把压缩状态侵入 CPU hot tier 或策略私有状态。
4. **三人共同**：系统稳定后统一完成性能、消融、比赛材料和最终 claim 审核。

