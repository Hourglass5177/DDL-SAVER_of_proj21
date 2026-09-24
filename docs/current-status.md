# DDL-SAVER 当前状态（2026-09-25）

## 已完成，不重做

- 比赛版为三级KV数据面上的 `LRU + reuse_prefix` 双专家Regret2；last-copy支撑数据迁移。正式业务抢占为单victim `preemption`。
- 冻结主矩阵29/32条合格结果：SAVER、native、vLLM APC各8条，LMCache 5条；每场800请求、560评分请求。
- LMCache在Multi-turn RAG、Mixed Production、Long Chat中失败，保留N/A；Long Chat已独立补跑失败，不能写成未执行。
- 两个护栏已完成；8+2合计33条容量/对称护栏合格、37条可报告结果。no-reuse命中与容量为N/A。
- 汇总为 `experiments/final-matrix-summary.json`，9张图在 `figures/final-matrix/`，答辩PPT已冻结；本次未更改这些工件。
- native显式关闭APC；缓存恢复输出探针使用同缓存边界GPU reference。演示前端已有加载/窗口进度与中文摘要。
- 独立active-KV容量287/159＝1.805×；集合抢占专项总重算7811→6445 tokens。两项不归因于Regret2，不与跨请求倍率相乘。
- 此前WSL缓存清理已完成，推理环境与会话保留；本轮不再次清理环境、模型或比赛材料。

## 正式结果与证据边界

跨请求倍率取 `max窗口(可复用WSS × 连续物理前缀复用率)` 相对同场景vLLM APC的比值，
不含吞吐/TTFT门槛，不跨场景平均。80%命中、85%吞吐与150% TTFT用于另报服务合格容量。

SAVER倍率：LongDoc 2.024×、Multi-doc RAG 2.398×、Multi-turn RAG 0.925×、Long Chat 0.932×、
Tool Agent 1.761×、Coding Agent 5.553×、Shared Prefix 1.038×、Mixed 1.106×。
这是Qwen3-4B、RTX 5090D、160/192/224 blocks固定geometry下的系统结果，尚无同数据面LRU消融来隔离Regret2贡献。
Long Chat与Shared Prefix的TTFT和吞吐代价明显，不能只用容量倍率描述表现；完整比较见README。

本地保存的Multi-turn RAG原始工件位于：
`/mnt/f/OS-Contest/决赛材料/数据/ddl-cloud-2-formal-multi-turn-rag`。
它绑定历史commit `2348dd8`、dirty=false，含800条成功请求和正式/探针分离事件；目录中的批次progress记录两个场景，
本地仅保存其中Multi-turn RAG。内部仍保留原云端路径，不能直接作为本地resume目录。

## 本次收敛

- 本地规范压缩为实际工作原则；按用户要求支持按难度选用GPT-6子Agent，证据充分的结论直接采信。
- 删除个人 `experiment-agent`，精简论文与notebook skills，保留实用工具；系统/插件skills不变。
- README突出在线学习、三级保留能力与逐场景收益；策略/证据/实验说明集中到设计、业务负载和复现文档。
- 移除历史chain引擎及在线分支、无调用fixture adapters；正式Regret2、LRU、promotion、抢占和active-KV行为保持。
- 探索运行不再要求工作树干净，仍记录commit/dirty；正式发布结果绑定明确版本。
- 公共执行描述v2不再重复嵌入三份输入，兼容读取v1；历史样例序列化69,494,102→4,566,316 bytes（减少93.43%），原工件未修改。
- 聚焦验证累计404项通过，覆盖策略、manager、SSD、GPU hook、输入/runner、矩阵和scorecard。迁移测试及旧fixture问题已修正；6,390配置穷举在确认无关后中止，另3项大型workload用例未选入，不计作通过。
- 真实历史工件v1/v2比较一致；两个保留skills通过格式和代表任务检查，Markdown引用与 `git diff --check` 通过。
- 本次整理未运行新的原生/云端实验；GitHub镜像仍需沿用独立清理后的历史，不直接覆盖。

## 国创赛申报准备

- 项目完整名称为“DDL-SAVER：数据驱动的多层级自适应大模型上下文扩展与缓存优化系统”，保留原英文全称。按团队确认的信息准备本科生创意组材料：三人为在读本科生，未注册公司，非学校持有成果，暂无客户、导师及可证明商业成果。
- CLI已补齐 `report --result/--summary` 离线查看，修正N/A格式化，明确评分指标范围和不同请求规模；聚焦测试14项通过。实际读取Multi-turn RAG归档及Coding Agent摘要，未重跑原生推理。
- 最新计划书为 `E:\大学\3A 大三上\国创赛` 中的“产业化完善版”，直接以用户修改后的“修订版”Word为底稿，保留原有70段文字、2张表及图片，新增开源贡献、企业定制部署、PoC交付、收费结构和渠道合作内容，以及3张方案图、1张服务表。Word可编辑，本机Microsoft Word导出PDF为12页、约0.95MB；用户原Word、PDF及概述未覆盖。历史CLI截图仍为演示视频02:45的160请求结果，不混入800请求正式统计。新增商业方案按规划表述，图形化前端仍为后续重点；Logo、原始图及视频未修改。
- 未获确认的负责人和个人具体职责不作虚构；图形化、试用、上游贡献和商业化均按计划表述，尚未提交报名平台。

## 尚未解决与下一步

- Long Chat/Shared Prefix性能退化应先从已有请求、抢占和promotion工件定位；本次未改算法，也未重跑矩阵。
- 其余正式成功/失败和active-KV完整原始工件的本地位置仍需后续确认；现有摘要不能替代原始证据。
- GitLab保留原始历史；GitHub镜像曾单独清理8条错误联合署名，本地旧tracking refs不代表清理后的远端状态，禁止原样镜像覆盖。
- 本机是RTX 4060 Laptop 8GB；`proj21-vllm`保留vLLM 0.23.0/PyTorch 2.11.0+cu130与CUDA compiler13.2，但当前shell默认nvcc仍来自其他环境的12.4。
- 下一步优先图形化前端适配与真实需求验证；算法性能调查或独立消融另行确定范围，不重做已闭合实验。
