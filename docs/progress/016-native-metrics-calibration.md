# 原生四项竞赛指标闭环与当前基线

2026-07-15在原生Linux单卡Qwen3-4B环境完成四项核心指标的采集合同、资源校准和正式
边界验证。SAVER三级/MLT、LMCache physical retrieve、vLLM APC和无APC native均有
独立功能资格；当前完整单元回归为`271 passed`。

吞吐采用固定Poisson trace和TTFT/E2E SLO搜索最大可持续goodput。LMCache、APC、native
边界分别为2.5、3.0、2.5 RPS；SAVER即使降到0.125 RPS也只有62.5%请求满足固定SLO，
因此SAVER增幅保持N/A。该点仍有24.56%物理external-token命中并完成三级读写，说明
问题是显著SSD事务长尾和容量抖动，不是链路未发生。

有效工作集不再线性拉长单请求，也不再只验证一个热点。新`working_set_reuse`对整个
唯一前缀集合逐请求检查至少95% physical cached-token覆盖率和pairwise exact，使用指数
建区间、二分和边界三次确认。SAVER、LMCache、APC均稳定在7 prefixes / 11038 tokens，
8 / 12717为首个失败点，扩展倍数均为1.0x；SAVER在失败点虽有SSD迁移，但存在0命中
请求，因此不能宣称外部层扩大了稳定工作集。

runner同时修复了容量测点SSD payload生命周期、right-censored上限误报和不稳定边界
回退确认。详细方法、绝对指标、根因、工件和限制见
`docs/analysis/2026-07-15-native-metrics-calibration.md`。
