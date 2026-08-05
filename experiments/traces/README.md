# Trace工件合同

本目录只保存合同说明，不提交大型请求文件。生成结果放run-scoped `tmp/`，全部connector复用
同一只读`requests.jsonl`和`manifest.json`。

## 当前状态

`--trace-version v2`继续作为历史结构/连通性合同：480请求由6个场景标签 × 5个phase ×
16个通用角色组成，六场景复用同一A→B→A模板。旧v2 schema、coverage和工件保持可加载，
但不得写成最终适应性trace。

`--trace-version v3`是当前场景特有开发候选，仍为480请求和固定外层顺序，但六场景使用不同
状态机。逐请求新增scenario mechanism、state、reuse intent、prefix family/parent、session、
tenant、interference/pressure epoch和arrival scale。生成器按family→parent→member真实构造
token前缀；对话的turn-1→turn-2→turn-3是严格增长的token prefix链。

v3还记录每条请求与此前同family内容的最大token-ID LCP、来源request ID和LCP SHA。该值是
逻辑可复用上界，不预测物理命中或策略胜负。manifest保存family/parent lineage、场景状态机、
working-set逻辑单位和分段arrival身份；loader绑定catalog文本/SHA/prompt并重算state与
pressure合同，runner必须用实际tokenizer重算全部证据。六场景的状态拓扑先移除名称再比较
group/family/parent/tenant/session等值关系，不能用标签改名冒充不同机制。

当前v3已通过本地确定性/变异/loader聚焦测试，并在`db87c70`使用真实Qwen3-4B tokenizer、
实际KV geometry和固定资源完成单GPU最小资格及一次online/LRU物理分叉校准。`c947811`
另以两个固定pair闭合same-boundary正确性，但当前480 replay本身仍缺逐请求同边界oracle，
也没有顺序平衡、多seed或SLO边界证据，因此仍不是正式性能trace。

策略回放另有冻结的`policy-heldout-v1`布局：它复用v3内容合同，但固定Qwen3-4B revision、
480×4096、128 suffix、32 output、high-burst、2 RPS、seed `20260731`和独立content salt，
并按phase轮换scenario外层顺序。该布局只在calibration冻结alpha和策略semantic SHA后使用；
禁止根据heldout结果调参。默认canonical布局和既有v3工件保持不变。

结构策略Fast另有独立`policy-workload.v1`合同，实现在`experiments/workload_generation/`。它不
依赖真实tokenizer，以稳定content/parent-chain IR同源生成lookup-hash和canonical候选，固定8点覆盖
低/高压稳定、多租户突变与recall、渐变、RAG、增长对话、Agent工具分支和同对话模型切换。每点
manifest明确容量、namespace、block bytes和角色，quality同时给LRU与bounded/full控制。该suite
只用于低成本headroom和逻辑策略筛选，不能替代本目录v3的真实tokenizer、arrival和原生资格。

## 必须保留的工件字段

JSONL逐请求至少包含：

- request、scenario、phase、session、tenant和prefix group；
- prompt、output tokens、arrival offset和采样参数；
- tokenizer实测token数、prefix SHA和验证组；
- 内容来源和场景角色。

manifest至少包含：

- schema、生成commit、seed、tokenizer身份和内容来源；
- JSONL SHA256、arrival offset SHA256和完整profile；
- prefix文本/SHA catalog、按group计算的token-ID LCP；
- `reported_prefix_tokens`、`prompt_lcp_tokens`和LCP token SHA；
- 场景/phase/角色/tenant coverage。

runner必须重新加载目标模型tokenizer，复核tokenizer身份、prompt长度、prefix catalog和全部
group LCP。字符串前缀、相同seed或相同参数不能替代工件身份。

## v3场景合同

六类场景需要不同状态机：

| 场景 | 必须表达 |
|---|---|
| RAG | 热点文档A/B迁移；相似文档共享family prefix；趋势文档和一次性噪声；旧文档回访 |
| 多轮对话 | session内严格增长turn链；多session隔离/干扰；暂停会话和旧轮次再激活 |
| Agent | 共享system prefix；search/deploy工具分支；失败重试；分支回归 |
| 代码扫描 | repository→directory→file层级；跨文件依赖回访；扫描顺序和生成文件干扰 |
| 多租户 | 公共platform parent与tenant-private member分离；热点切换、邻居burst和公平probe |
| 冷热迁移 | A→B→A、phase分段arrival scale、冷扫描干扰和旧热集回访 |

`pressure_contract`只以唯一完整逻辑prefix为本地可复核单位，并明确
`runtime_calibration_required=true`。实际压力必须在原生环境结合AttentionSpec、KV groups、
adaptive probation和`--workload-gpu-blocks`校准；不能从manifest静态计数冒充实际容量比例。
`low_pressure`不应用arrival shaping，作为到达guardrail；`poisson/high_burst`按v3分段scale
物化且仍保持总平均request rate。不同profile各自生成独立bundle，不能事后切换。

## 生成和使用

结构策略Fast suite可按点生成：

```bash
python -m experiments.workload_generation \
  --output-dir tmp/policy-workload-v1 \
  --point multi-tenant-abrupt-recall
```

省略`--point`可一次物化全部固定点；性能冲刺仍应按`current-status`登记的顺序逐点执行，不能用并行
运行掩盖失败或重复LRU。输出的`requests.lookup-hash.jsonl`、`manifest.json`和`quality.json`共同构成
analysis-only输入。

```bash
python experiments/generate_adaptive_trace.py \
  --model-path /path/to/local-model \
  --output-dir tmp/scenario-adaptive-trace-v3 \
  --trace-version v3 \
  --context-len 4096 \
  --suffix-len 128 \
  --output-len 32 \
  --request-rate 2 \
  --arrival-profile high_burst \
  --seed 42
```

正式策略heldout只允许以下冻结命令：

```bash
python experiments/generate_adaptive_trace.py \
  --model-path /actual/Qwen3-4B/revision-1cfa9a7208912126459214e8b04321603b3df60c \
  --output-dir tmp/policy-heldout-v1 \
  --trace-version v3 --layout-variant policy-heldout-v1 \
  --context-len 4096 --suffix-len 128 --output-len 32 \
  --request-rate 2 --arrival-profile high_burst --seed 20260731
```

当前仍只允许`connectivity-only`或明确的diagnostic：

- 固定JSONL、manifest和arrival offsets；
- 验证request ID、prompt SHA、LCP、phase/session/tenant、输出和资源；
- 不搜索RPS、容量或总体胜负；
- 不把发生的外部恢复写成正式goodput。

`db4ba68`的1 RPS ghost-clock pair只是复用同一v3 trace、manifest和arrival来证伪时钟机制；
trace本身不预测CPU-primary/SSD-promotion来源。来源必须由run-scoped
`external_gpu_load_prepared/completed`和physical-key/logical-position双账闭合，任一门禁
失败则点无效。该本地runner尚未上云，不能据此增加新的trace性能结论。

少量校准必须按scenario/state/reuse intent归属成功`promotion_gpu_load_completed`的
key/position/`tokens`等权威物理事件；物理完成计数与policy action门禁分离。观察online/LRU
victim或probe恢复key/token的非空对称差。仍只有权重差异时返回trace/策略
设计，不能通过增加seed或运行矩阵绕过，也不能预设online一定更好。

跨模式trace SHA、arrival SHA、请求数、tokenizer或coverage不一致时结果无效。生成器只使用
本地tokenizer，不在测试中静默下载。
