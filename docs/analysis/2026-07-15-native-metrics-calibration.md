# 原生 Linux 四项竞赛指标校准与审计报告

日期：2026-07-15  
状态：采集合同与正式边界方法已闭环；当前配置暴露显著性能和容量缺口

## 1. 范围与证据边界

本轮在单卡Qwen3-4B上校准四项比赛核心指标：物理KV命中率、平均访问延迟、有效
上下文工作集扩展倍数、SLO约束goodput增幅。实际环境为RTX 4090 24 GiB、约12核
CPU、cgroup有效内存约90 GiB、XFS数据盘、PyTorch 2.11/CUDA 13.0、vLLM 0.23.0、
LMCache 0.4.7。这里只记录本次实际环境，不把设备型号硬编码为后续事实。

goodput固定Qwen3-4B、context 2048、output 32、16个prefix、32个测量请求、Poisson
到达；SLO在结果前固定为TTFT不高于1000 ms、E2E不高于5000 ms、至少99%请求达标，
achieved/offered不低于0.90。SAVER测点还必须发生SSD demote/promote和物理external hit。

容量固定相同单请求长度和GPU/CPU预算，使用`working_set_reuse`对全部唯一前缀执行
冷填充、预热回放和测量回放。每个恢复请求的API physical cached-token覆盖率必须不低于
95%，reference/recovery逐一exact，探索点单次、边界三次确认。结果只表示“已完成前缀
工作集的可复用容量”，不表示单个活跃请求可以突破vLLM的`max_model_len`。

## 2. 当前功能资格

clean commit `81d9e70` 上，云端完整单元测试为`271 passed`。三种容量模式资格均通过；
native资格来自同数据面祖先`e37f359`，用于goodput对照。

| 模式 | 正确性 | 物理资格证据 | 资格cold/recovery TTFT |
|---|---:|---|---:|
| SAVER | exact、零错误 | MLT双向，SSD读写、demote/promote、external token非零 | 148.8 / 281.2 ms |
| LMCache CPU | exact、零错误 | physical retrieve 128 tokens，retrieve count非零 | 139.5 / 72.3 ms |
| vLLM APC | exact、零错误 | API cached token 256 | 164.8 / 76.4 ms |
| native | exact、零错误 | 显式关闭APC，cached token为0 | 仅作无复用对照 |

资格workload按后端语义定点制造能力，表中延迟不能横向比较。SAVER资格的四段平均延迟
为GPU到CPU 136.6 ms、CPU到SSD 1563.5 ms、SSD到CPU 70.2 ms、CPU到GPU 1.65 ms；
LMCache资格的物理retrieve均值约2.27 ms。

## 3. SLO goodput结果

clean commit `e37f359` 的正式搜索结果如下。所有通过边界均包含三次同RPS通过样本
（探索一次加两次确认）；绝对值取通过样本中位数。

| 模式 | 最大可持续RPS | request goodput | TTFT mean/p99 | total token/s | 相对native goodput |
|---|---:|---:|---:|---:|---:|
| SAVER | N/A | N/A | 见低负载失败点 | N/A | N/A |
| LMCache CPU | 2.5 | 2.268 req/s | 379.9 / 684.9 ms | 4716.6 | -2.64% |
| vLLM APC | 3.0 | 2.709 req/s | 255.7 / 496.6 ms | 5635.3 | +16.33% |
| native | 2.5 | 2.329 req/s | 236.2 / 419.5 ms | 4844.3 | 基线 |

SAVER在0.5 RPS先失败，随后按固定合同向下验证0.125 RPS，仍只有62.5%请求满足SLO。
该点32/32完成、零错误、实际吞吐0.1224 req/s、goodput 0.0765 req/s、TTFT均值
1574.3 ms、p99 4749.1 ms、E2E p99 5475.0 ms。物理external hit为16096/65536
prompt tokens，即24.56%；demote 1868、promote 875。它证明三级链路工作，但不能形成
“SAVER吞吐提升”结论，更不能用0.0765与其他模式的可持续边界计算增幅。

## 4. SAVER低负载长尾根因

0.125 RPS仍出现长尾，不是并发活锁或请求错误。32个请求触发约4.4 GB SSD发布、
2.06 GB SSD回读和62次SSD驱逐；SSD store batch均值约6.60 s、最大约19.27 s，SSD
load均值约0.784 s、最大约1.149 s。前13个请求大多低于1秒，随后部分TTFT跳到4秒以上。

写放大主体不是同一个key无限重复发布：1868个published block中有1816个唯一key，
与该trace产生的大量唯一完整KV块一致；主要问题是当前准入/批写/fsync和回读路径在
小CPU池、4 GiB SSD容量下发生持续写入及容量抖动。正确性和fail-open已保证，但同步
冷层事务的尾延迟尚未被隐藏，因此属于下一阶段P0性能问题。

历史上并发恢复工作集超过CPU primary时还会出现promotion thrash。commit `4785494`
增加单promotion owner、竞争请求fail-open重算和无进展超时后，原长期deferred请求均能
结束；fallback不计命中。当前低负载运行32/32结束，说明活锁修复有效，但不等于性能达标。

## 5. 有效工作集方法修正

旧容量runner只写入一个target、用大量filler施压、最后验证target。策略可以保护该热点
并淘汰绝大多数filler，把全部filler token计入容量会严重高估。旧搜索还会在人工上限
仍通过时把上限写成“最大值”，边缘确认失败时直接返回N/A。

本轮完成三项修正：

1. `working_set_reuse`循环回放整个唯一前缀集合，逐请求检查命中覆盖率并逐一exact；
2. `--max-fillers`仍通过时标记right-censored，只报告下界，扩展倍数保持N/A；
3. 候选确认首次失败即成为失败上界，自动回退确认次高通过点，避免浪费和过高结论。

SAVER测点SSD root限定在point目录，服务退出后默认仅删除可重建payload，保留结果、日志、
raw metrics和`ssd_payload_cleanup.json`。最终9个SAVER测点均完成清理，云盘没有随搜索线性
增长。

## 6. 正式有效工作集边界

clean commit `81d9e70`，CPU预算1 GiB、SAVER SSD预算4 GiB、GPU utilization 0.40：

| 模式 | 稳定通过边界 | 首个失败点 | 扩展倍数 | 边界来源 |
|---|---:|---:|---:|---|
| SAVER | 7 prefixes / 11038 tokens | 8 / 12717 | 1.0x | GPU APC |
| LMCache CPU | 7 prefixes / 11038 tokens | 8 / 12717 | 1.0x | GPU APC |
| vLLM APC | 7 prefixes / 11038 tokens | 8 / 12717 | 1.0x | GPU APC |

三个边界均3/3确认，所有正式点clean且commit一致。SAVER的8-prefix失败点仍有external与
SSD promotion，但最差请求仅命中18.11%；LMCache和APC的8-prefix最差覆盖率约1.15%。
SAVER在祖先commit上曾单次通过8、12甚至13个前缀，但确认运行发生0命中请求，证明这些
点不稳定，不能作为容量。当前结论是三级链路真实可用，但尚未把“整个工作集稳定可复用”
的容量扩大到APC以上。

## 7. 结论与下一步

已经可以成立：四项指标都有结构化采集和拒绝无效结论的门禁；SAVER三级/MLT正确性、
SSD物理读写和external hit真实存在；容量方法不再依赖OOM线性扫描或单热点；runner不会
因测点payload耗尽云盘。

仍不能成立：SAVER在固定SLO下有正goodput增幅；有效工作集扩展大于1.0x；当前策略能
稳定利用外部容量；单卡Qwen3-4B结果可推广到多模型、多GPU或其他设备。

下一阶段优先级：

1. 拆分SSD store排队、序列化、fsync、eviction与load阻塞时间，减少写放大和同步长尾；
2. 策略层调整准入、热点保护和整工作集公平性，使external层在8-prefix以上稳定接管；
3. 数据层性能稳定后，用同一固定合同复跑最窄的8-prefix容量点和0.125 RPS点；只有两者
   出现正向变化，才扩展完整矩阵、模型适配或消融。

原始工件：

- goodput：`/root/autodl-tmp/proj21/tmp/codex-competition-e37f359-20260715/`
- 容量：`/root/autodl-tmp/proj21/tmp/codex-capacity-81d9e70-20260715/`
- 两个根目录均包含`MANIFEST.sha256`；原始工件不进入Git。
