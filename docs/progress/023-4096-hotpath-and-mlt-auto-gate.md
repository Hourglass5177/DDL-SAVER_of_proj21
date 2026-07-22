# 4096热路径与MLT自动门禁

本阶段在不改变完整块、SSD事务、refcount、命中定义或策略逻辑动作的前提下，完成三项数据
热路径整改：将adaptive确定性tail拒绝批量化并按`decision_count`恢复逻辑统计；修正MLT任务
总时延口径；缓存静态KV几何并用锁页host块索引异步生成设备slot mapping。相同4096 trace
下，策略遥测由约3.2 MiB降至约0.42 MiB，D2H/H2D mapping准备均降至约0.23 ms。

原生定点同时发现：当前MLT在实际服务中的D2H/H2D约111.7/26.2 ms，而vLLM native copy约
2.7/1.7 ms。提交`8e4f354`因此把默认`auto`从单纯能力门禁升级为“能力、CUDA正确性、相对
性能”三重门禁：启动时交替测量三次4-block roundtrip中位数，MLT超过native的1.25倍就明确
回退并记录requested/effective、ratio与原因；`on`仍可强制MLT做功能和专项优化。本次原生
测得ratio=1.565，`auto`正确选择native，不能把旧MLT功能证据写成当前性能收益。

同一16请求、1 RPS trace上，最终SAVER-auto与native/no-APC均只有75%请求满足1000 ms TTFT
SLO，且都在learn/adapt的相同密集到达簇失败。两者TTFT mean/p95分别约563/1286 ms与
544/1290 ms；这说明剩余定点失败主要含基础服务排队，不能靠放宽SLO或篡改trace解决。
该trace是定位诊断而非正式结论，下一阶段应使用锁定长trace、相同资源与重复RPS搜索比较
最大可持续goodput；MLT优化则以`on` exact及通过相对native门禁为独立验收标准。

最终commit `19f684c`在本地和clean原生Linux均通过396项`tests/test_saver`；其聚合器只读
重放P6原始事件后完整保留MLT/native微秒值、ratio、阈值和门禁结果。逐点数值、命令边界、
工件目录和manifest见`handoff/gzy/2026-07-19-4096-hotpath-remediation.md`。
