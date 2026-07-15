# 四项比赛核心指标整改报告

日期：2026-07-15
状态：原生功能资格与校准完成，正式goodput/有效工作集边界因云端中断待续

## 1. 问题结论

此前四项指标虽然都有JSON字段，但不能形成完整证据：SAVER物理命中没有请求归属却
强算warm rate；SSD恢复延迟未进入主telemetry；reference耗时进入吞吐分母但token
未进入分子；无基线时ratio默认为1；上下文倍数来自昂贵且语义错误的单请求OOM扫描。

这些是benchmark和证据层缺陷，不推翻已通过的三级数据面正确性门禁，但会直接影响
比赛性能结论可信度。旧性能矩阵和旧context sweep继续保持撤销状态。

## 2. 新指标合同

### KV缓存命中率

- SAVER分子只取成功`cpu_to_gpu_complete`的物理token，分母为同一测量窗口内全部
  prompt token，并同时保存source、分子、分母和validity。
- 分子大于分母或存在请求错误时指标无效，不再截断为1。
- run-scoped传输事件不能可靠归属到单一HTTP请求，故SAVER warm-only rate为N/A；
  不用TTFT或scheduler lookup代替物理命中。

### 平均访问延迟

- 用户视角：按cold、GPU reference、pressure、recovery分别保存TTFT/E2E的
  count/mean/p50/p95/p99/max。
- 数据面视角：GPU→CPU、CPU→SSD、SSD→CPU、CPU→GPU成功batch分别保存同样分布。
- SSD延迟从job提交到完成，包含队列等待和实际I/O；CPU/GPU延迟使用handler完成时间。
  无成功样本为N/A，不写0，也不拿策略EWMA冒充实测值。

### 有效上下文长度扩展

当前架构管理已完成请求的外部prefix KV，不拥有活跃请求attention分页，因此单请求
`max_model_len` OOM不能表达系统价值。报告明确把活跃请求扩展字段保留为N/A；赛题
工作集指标定义为：固定单请求长度和资源预算下，仍能
再次物理命中的最大唯一KV工作集token数，相对vLLM APC GPU-only工作集上限的倍数。

搜索先按filler数指数扩张建立成功/失败区间，再二分；探索点一次，最终边界三次。
成功要求零请求错误、reference/recovery exact，且APC/API或SAVER external存在物理
reuse。这样不会把重算成功写成容量扩展。

### 吞吐率提升

单次顺序workload只报告request、output-token和total-token绝对吞吐，没有配对基线时
ratio=N/A。正式吞吐采用在线服务goodput：固定prefix-repetition trace，Poisson到达，
显式TTFT/E2E SLO，要求请求全部完成、零错误、至少99%请求满足SLO且系统能跟上
offered RPS；SAVER测点还必须发生SSD demote/promote和external hit。

RPS先指数扩大，再二分定位最大可持续值，最终边界重复两次；固定greedy解码并用
`ignore_eos`保证各模式输出长度一致。主增幅为SAVER最大可持续goodput相对同配置
native、APC和LMCache各基线的配对比例，同时保留output/total-token吞吐。方法参考[vLLM bench serve官方参数](https://docs.vllm.ai/en/v0.14.0/cli/bench/serve/)
和[MLPerf Inference Server场景](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc)。

## 3. 实现

- `src/integration/vllm/metrics.py`：请求phase/role、严格吞吐窗口、原始命中账、分阶段
  延迟、三类绝对吞吐和N/A语义。
- `src/integration/vllm/offloading/{metrics,ssd_tier}.py`：四段成功任务延迟分布。
- `src/runtime/competition_metrics.py`：可测试的指数建区间、二分和边界确认算法。
- `experiments/run_competition_metrics.py`：正式门禁校验、vLLM Poisson goodput搜索、
  有效工作集搜索、配对增幅和结构化工件。
- LMCache 0.4.7通过公开内部metrics API采集Prometheus前后差值；scheduler/worker
  registry按字段取累计最大值而不相加，既避免共享collector重复计数，也保留角色分工
  的lookup/retrieve字段；物理retrieve token、APC token和
  lookup token分账，容量搜索不再默认排除LMCache。
- `saver_bench.py --capacity-fillers`：固定请求长度的工作集probe；旧
  `--expansion-sweep`明确拒绝执行，防止继续生成错误结论。

正式模式要求四个gate结果来自同一clean commit和逻辑模型，并分别证明对应物理
能力。功能资格压力允许不同，且其性能不可横向比较；正式测点由单一编排器统一资源、
trace和SLO。native命令显式传`--no-enable-prefix-caching`，防止vLLM版本默认值把
APC混入零复用基线；native gate若观察到APC token会失败。`--diagnostic`只调试编排，
不可进入比赛材料。

## 4. 本地验证与限制

- 当前commit `4785494`本地与原生Linux均为`263 passed`。
- WSL Qwen3-1.7B `saver-offload --smoke`：5/5请求成功、`exact_match=true`；API
  cached token为256，SAVER external token为0，两者没有混账；四个请求phase均有延迟
  分布，SSD load和CPU→GPU没有成功样本时保持N/A；单run吞吐ratio和context factor为
  N/A。工件位于`tmp/metrics-remediation-wsl-final/`。
- 旧`--expansion-sweep`入口已验证会在启动模型前明确拒绝并指向新编排器。
- WSL LMCache smoke启用内部metrics API后5/5 exact，计数器可用；该小压力下物理
  retrieve为0而API/APC cached为256，证明两类计数没有混账。正式门禁会拒绝这种
  只有APC命中、没有LMCache retrieve的结果。

WSL smoke只验证schema和功能路径，不是goodput、tier latency或容量边界的正式结论。
原生Linux已在`edde41d`完成四模式功能资格；校准发现并在`4785494`修复并发SSD
promotion活锁。由于源码commit变化，正式报告前仍需在`4785494`重签四模式资格，
再续跑边界搜索。详见`docs/analysis/2026-07-15-native-metrics-calibration.md`。

当前仍不能成立的结论：SAVER吞吐提升百分比、有效上下文扩展倍数、LMCache在压力
workload下的物理外部命中率及多模型/多GPU结果。SLO值必须在正式测试前由团队按比赛场景固定，不能看到
结果后调整；若SAVER在prefix trace中没有SSD物理恢复，该测点按失败保留，而不是降低
压力获取通过。
