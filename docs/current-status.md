# DDL-SAVER 当前状态（2026-08-18）

本页是动态状态唯一来源；历史过程交给 Git，不在这里重复维护。

## 已完成

- 正式策略冻结为 GPU/CPU/SSD 三级数据面 + last-copy + `LRU + reuse_prefix` 双专家 Regret2；第三专家与 `reuse_recency` 不进入正式 arm。
- 8 个主流业务场景已经使用 progressive-capacity 长 trace 完成 SAVER、native GPU-only、vLLM APC 主矩阵；每场 800 requests、560 scored requests。
- 当前主矩阵获得 29/32 条合格结果：SAVER 8/8、native 8/8、vLLM APC 8/8、LMCache 5/8。
- LMCache 0.4.7 只应用公开、最小、透明的 local-disk 竞态补丁；Multi-turn RAG、Mixed Production 与
  Long Chat 均在严苛低资源配置下失败。Long Chat 已实际独立补跑，日志显示持续内存块分配失败且无可驱逐
  candidate，未产出合格 result，因此仍记为 N/A。
- vLLM 0.23 的 `native` arm 已修复为显式关闭 APC；输出 probe 已改为按实际测得缓存边界建立 GPU reference，避免 cache miss 被误判成输出错误。
- 抢占专项数据已纳入 README、PPT 与图表：集合规划总重算 `7811 → 6445 tokens`，相对 native 降低 `17.5%`，抢占次数 `7 → 5`；Agent `4460 → 2149 tokens`。
- 跨请求有效上下文主指标已修正为每窗口 `reusable WSS × continuous physical prefix reuse rate` 的
  最大值相对同场景 GPU-only vLLM APC；原80%命中/吞吐/TTFT门槛改为独立服务合格容量。
- README、队友最终答辩 PPT（实际 29 张幻灯片）、约 10 分钟逐页讲解稿、最终汇总 JSON 和 9 张图表已按新口径生成；
  Long Chat 的实际失败证据已统一写入材料，不能把 N/A 描述成“未执行”。
- 实机演示前端已增加真实阶段进度：模型加载每 10 秒报告状态，请求回放按 workload 窗口显示进度条，
  并明确区分“完成真实运行”和“复用已有合格结果”；结束后以中文摘要展示请求成功数、物理命中率、
  吞吐量、首词元延迟、耗时和资源峰值。单系统演示不生成多系统 scorecard 属于正常情况。

## 正式主矩阵摘要

结果文件为 `experiments/final-matrix-summary.json`，图表在 `figures/final-matrix/`。倍率以同场景 GPU-only vLLM APC 为分母，严格按连续通过命中、吞吐和 mean TTFT 资格条件计算；没有通过完整容量窗口的场景显示 N/A，不跨场景平均。

| 场景 | SAVER 跨请求倍率 | SAVER 命中 | SAVER 吞吐 tok/s | vLLM APC 命中 | native 命中 |
|---|---:|---:|---:|---:|---:|
| LongDoc | 2.024× | 74.70% | 5355.0 | 28.38% | 0.00% |
| Multi-doc RAG | 2.398× | 30.33% | 4005.6 | 15.51% | 0.00% |
| Multi-turn RAG | 0.925× | 45.42% | 8117.9 | 39.76% | 0.00% |
| Long chat | 0.932× | 44.36% | 8011.1 | 59.19% | 0.00% |
| Tool Agent | 1.761× | 51.19% | 6055.6 | 32.30% | 0.00% |
| Coding Agent | 5.553× | 67.45% | 3462.2 | 10.70% | 0.00% |
| Shared prefix | 1.038× | 78.87% | 7090.0 | 72.96% | 0.00% |
| Mixed | 1.106× | 48.73% | 6249.1 | 44.12% | 0.00% |

## 护栏摘要

8+2 汇总文件还包含两个不参与主容量倍率的退化护栏：对称护栏四系统均合格；seeded no-reuse 四系统均完成
800 请求开销测量，命中率与容量倍率按定义为 N/A。SAVER 在对称护栏吞吐 `4381.7 tok/s`，vLLM APC 为
`4381.6 tok/s`；no-reuse 吞吐 `252.1 tok/s`，SAVER mean TTFT `14.57 ms`，native `13.04 ms`。
总计 33 条容量/对称护栏合格结果，37 条可报告结果（另 3 条 LMCache 主场景 N/A）。

独立单请求 active-KV 容量为 `287/159 = 1.805×`，不与跨请求倍率相乘。

## 本轮交付状态

- 8+2 汇总、9 张图表和 README 已冻结；当前采用队友完成的代码增强版答辩 PPT，并配套可直接照读的
  约 10 分钟逐页讲解稿。核心结构集中为数据层、双专家在线学习、真实矩阵和证据边界。
- 仓库收口已删除旧版 PPT、旧版讲解稿、旧 PPT 生成器与可再生缓存，并统一当前四系统、双专家和
  有效上下文口径；注册 workload 聚焦测试 `2 passed`，Markdown 链接、PPT/讲解稿 29 页对应关系和
  `git diff --check` 均通过。本轮未重跑完整 `tests/test_saver`，不把聚焦结果表述为全量通过。
- 本轮成果已按用户授权完成 gzy → develop → main 的提交、合并和推送；分支操作前后均确认 `AGENTS.md`/`CLAUDE.md` 存在、可读且逐字一致。

## 证据边界

- 当前主矩阵是单模型、单卡 RTX 5090D、固定 tier geometry 的比赛实验，不把它表述成通用生产结论。
- native 是显式关闭 APC 的 GPU-only 基线；vLLM APC 是显式开启原生 APC 的容量分母。
- 外部访问延迟只有在真实 CPU/SSD 到 GPU load 遥测可比时报告；不可比系统写 N/A。
- 命中只使用完整 payload、真实物理 load 与连续前缀计数；失败请求、目录、策略事件和文件数不算命中。
