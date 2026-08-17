# 正式 benchmark 证据合同

业务矩阵的结论必须同时绑定注册 workload、注册 arm、公共 runtime profile 和结果目录中的实际字节。
路径、命令行、自报 point ID 或策略名都不能单独作为证据。

## 注册对象与唯一入口

正式套件固定为 8+2 场景、progressive capacity trace 和四个 registry arm：
`saver`、`lmcache`、`native`、`vllm_apc`。arm ID 唯一决定 backend、APC、policy、专家名单和
preemption；runner 不接受自由覆盖。
旧 `chain`、offline replay 与 competition runner 已废弃并从活跃实现删除，历史只保留在 Git。

`native_runner` 只接受当前 `--help` 暴露的输入：模型、trace、可选 manifest/events、输出目录、
`--arm`、`--logical-block-bytes`、可选 reference、网络/服务名、GPU 利用率、启动超时和 identity spill
上限。它不接受旧式 `--policy`、`--gpu-blocks`、`--cpu-gb`、`--ssd-gb`、`--request-rate` 或自由
`--server-arg`。

`native_profile` 从注册 manifest、模型内容、仓库源码、vLLM、环境、SSD mount 和公共服务参数构造一个
common profile；runner 只把 registry arm 与该 profile 绑定到同一次执行。四系统比较的 trace、tokenizer、
arrival、geometry、服务配置、资源采样和 client contract 必须逐字段相同。

## 输入 bytes 与注册重生成

runner 对 `requests.jsonl`、`manifest.json`、`events.jsonl` 各稳定读取一次，得到不可变 bytes。随后：

- `registered_workload.py` 根据 manifest 的 catalog/axis selection 重新编译 point、窗口、rows、manifest 和 events；
- `build_native_input_snapshot` 比较原始 bytes 摘要、canonical row 摘要、manifest 摘要和 event 摘要；
- 执行只解码 snapshot bytes，不在执行中回读调用方路径；
- `inputs/requests.jsonl`、`inputs/manifest.json`、`inputs/events.jsonl` 作为结果的一部分持久化。

因此 tokenizer/APC token identity、data plane、score windows 和 formal event identity 来自同一份实际输入，
不能把预先生成的身份与另一份 trace 拼接。

## formal events、terminal barrier 与 probe 隔离

server 为每个 formal request 写出 terminal event。runner 在停止计分前等待：所有注册 request ID 各有一个
已 flush 的 terminal；随后还必须出现 `native_run_quiescent`，并确认 active requests、transfer jobs、tier
pending jobs、primary inflight blocks、promotion work 全为零。缺任一请求、出现未知 ID、存在 parse error、
quiescence 不满足或 server 提前退出都 fail-closed。

当最后一个 request 已终止但 connector 仍有 CPU store、SSD I/O、promotion 或 primary reference 时，锁定的
vLLM patch 将该后台状态计入 `Scheduler.has_unfinished_requests()`，继续执行零请求 drain step；只有 manager
统一轮询并清空全部状态后才发出一次 quiescence。barrier reducer 同样强制要求 `promotion_work` 字段存在且为零。

SAVER 的 barrier 通过后，runner 将稳定的 runtime event namespace 复制为 `events/`，并以它计算正式 metrics、
physical reuse 和外部 KV latency。之后才允许 output probe/isolation；probe 产生的
`runtime-events-after-formal-cut` 只作资格/诊断，不能回写 `events/` 或改变 formal denominator。
非 SAVER 系统使用完成请求屏障、API `cached_tokens` 和各自 backend metrics；LMCache 的实际配置与
retrieval 指标写入结果，native 与 vLLM-APC 不伪造外部访问延迟。

## 最小 runtime 记录

profile 记录 git commit/dirty、完整 argv、resolved server/KV config、环境、SSD filesystem、路由与 client
contract。`process_start` 记录实际 Python、SAVER
metrics/spec/manager/policy module 和 vLLM scheduler/worker module path。scheduler 与每个预期 worker rank
分别上报 role、rank、world size、PID 与模块路径；预期 worker world size 属于 run profile。rank 缺失、重复 PID
或 world size 不一致时结果不合格。这里不计算源码、模型、profile 或工件的内容摘要。

## raw recomputation

结果目录至少包含 `requests.jsonl`、必需的 `resource-samples.jsonl`、`inputs/`、非空 `events/` 和最终
`server.log`。正式报告直接保留这些原始工件，不额外构造内容 seal。

`scenario_scorecard` 不信任结果里已经写好的派生数字，而是重新计算：

- request 成功数、失败数、时长和总 token 吞吐：由输入 `requests` 的注册身份/窗口与输出 `requests.jsonl` 的
  terminal、时长和 token 字段共同重算；
- scored physical prefix reuse：由输入 `requests`、输出 `requests.jsonl`、注册 score IDs 和 formal events 重算；
- external KV access latency：由输入/输出 requests 与 formal SAVER events 重算；
- resources：由 `resource-samples.jsonl` 原始采样重算，不接受 `result.json` 中预写的资源摘要；
- SAVER 汇总和 terminal/quiescence barrier：从 `events/` 原始文件重新聚合；
- 输入、workload、arm 与 profile：核对实际加载的结构化字段。

任一 raw artifact、声明路径、result payload、输入 snapshot、事件树或派生值不一致，都不能进入 scorecard。

跨请求有效上下文主指标按窗口计算 `reusable WSS × continuous physical prefix reuse rate`，取每个 arm
的最大等效可复用工作集，再除以同场景 GPU-only `vllm_apc` 的最大等效值。80% 命中、85% 吞吐和
150% mean TTFT 只用于另行报告 `service_qualified_capacity`，不参与主倍率，也不把低于门槛但存在
真实复用的结果改写成 N/A。

## resume

矩阵 driver 按 `scenario × point × arm` 使用明确目录。resume 直接核对 plan 中的场景、容量点、arm、profile
字段、结果状态和必需原始工件；缺失或失败的 run 不冒充完成结果。无需 external pin 或任何替代指纹。

正式 scorecard 仍按场景逐组输出五个 headline 指标，不跨场景平均；active-KV +1 赛道另行记录，不进入该
scorecard。
