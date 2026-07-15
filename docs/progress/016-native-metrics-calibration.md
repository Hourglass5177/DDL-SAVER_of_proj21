# 原生竞赛指标资格与负载校准

2026-07-15在原生Linux上确认四模式功能资格采集可用：SAVER三级/MLT、LMCache物理
retrieve、vLLM APC命中和显式无APC native均能被独立门禁。固定SLO校准进一步证明，
能触发真实SSD恢复的1 GiB CPU配置与只在CPU命中的4 GiB配置必须分开，不能为了更好
性能数字取消三级物理门禁。

正式goodput首点发现vLLM tier manager在“并发恢复总工作集大于CPU primary”时会发生
promotion thrash。SAVER增加单请求promotion owner、竞争请求fail-open重算和有进展
超时；修复后原本长期deferred的32请求全部结束且三级事件仍非零。详细证据见
`docs/analysis/2026-07-15-native-metrics-calibration.md`。

本阶段完成的是资格采集、资源校准和活锁修复，不包含正式goodput增幅或有效工作集
扩展倍数；云端入口中断后，两项边界搜索保持N/A。

