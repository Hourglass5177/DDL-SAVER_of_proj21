# 在线自适应Benchmark与系统开销合同

## 阶段目标

本阶段把决赛性能评估从单一临时`prefix_repetition`升级为可审核、可冻结、可分阶段的在线
trace，并将比赛20%系统开销与goodput放到同一测量窗口。数据面、SSD事务、命中定义和
vLLM生命周期没有改变。

## 已完成

1. `adaptive_trace.py`定义版本化JSONL：RAG、对话、Agent、代码扫描、多租户、mixed，
   每个请求含cold_start/learn/shift/adapt、tenant/session/prefix group、arrival offset、
   tokenizer实测长度、同prompt语义观测组和reuse ground truth。manifest记录commit、seed、
   tokenizer、sampling、来源/许可证和SHA256。
2. 正式goodput统一回放custom dataset，关闭显式warmup；原生no-APC重算校准仍使用独立
   冷前缀，避免复用trace污染画像。
3. 每个point把vLLM detailed result绑定到trace，要求请求错误为零、数组与长度完整；同缓存
   边界的输出digest严格一致。cold完整prefill与cached/open-tail、或不同RPS/动态batch的
   跨模式digest差异保留为数值路径诊断，不自动否决性能点，也不替代同缓存边界GPU reference
   功能门禁。请求错误、缺数组或缺观测组都不能通过。
4. 正式窗口采集CPU core-seconds、raw/配额归一利用率、p50/p95、RSS、GPU进程显存、
   NVML可用时的进程SM利用率、process I/O、启动时间和采样器自身duty。资源不可用时
   正式point失败；请求结束后的遥测settle不计入请求性能或资源窗口。
5. 汇总phase延迟/SLO、shift恢复滞后、旧热点回归和可归属策略事件。物理miss与recompute
   token无法逐请求归属时明确N/A。
6. SSD store/load完成key按timestamp建立本窗口backing复用血缘；结果标记右删失，不能
   当作长期最终价值。最终结果同时给收益、成本和Pareto关系，不合成单一排名。
7. 默认按独立seed打乱mode顺序；支持预生成locked trace，避免开发过程反复改变测试集。
8. 本阶段的v1正式`mixed` trace合同收紧为显式80条（5场景×4阶段×4角色），并在manifest写入逐cell
   coverage：每cell同时有exact pair和same-prefix different-tail；`learn`重复A、`shift`切至B、
   `adapt`重复B并受控回归A，多租户所有兼容identity保持tenant隔离。非诊断runner拒绝coverage
   不足、manifest不一致或未预先锁定的mixed trace；行级prefix SHA与manifest去重prefix catalog
   还会复核prompt真实以同一prefix开始。这是本地合同实现，不是服务或性能证据。

后续决赛正式合同已升级为480请求trace v2和精确arrival replay；当前入口与证据规则见
`024-data-layer-structural-optimization.md`及`docs/reproduction.md`，本页的80请求合同只保留为
v1阶段记录。

## 验证与证据边界

本地WSL执行`python -m pytest tests/test_saver -q`，结果`357 passed`。随后用本地Qwen
tokenizer生成64请求mixed trace，当前vLLM 0.23 custom dataset加载器成功按顺序读取，
request ID为`current-0..63`，输出长度均为8，实测prompt均为512 tokens。过程中发现
custom loader缺`pandas`会直接失败，已补入requirements。上述结果不证明vLLM服务回放、
原生NVML采样、三级性能或在线策略收益。最新原生Linux验证前，历史结论仍按README处理。
本地WSL短smoke还因所选ModelScope目录只有tokenizer、没有模型权重而在vLLM加载阶段失败，
未进入SAVER路径；失败工件为`tmp/adaptive-wsl-smoke/`，不能据此判断本轮服务级行为。

## 下一步

先在clean commit上运行一个8至16请求的mixed diagnostic，检查vLLM 0.23 custom参数、数组
对齐、x-request-id策略归因和资源采样；通过后只跑一个2048与一个4096的四模式定点，不启动
完整矩阵。若P0门禁全部通过，再冻结各单场景trace并安排三个mode-order seed。压缩、多模型、
多GPU和完整消融继续后置。
