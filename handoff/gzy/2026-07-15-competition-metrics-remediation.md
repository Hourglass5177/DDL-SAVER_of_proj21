# 2026-07-15 四项核心指标整改交接

## Scope

修复KV缓存命中率、平均访问延迟、有效上下文扩展倍数和吞吐率提升的采集、聚合、
搜索和证据门禁。起点commit为`111dbf5`。

## 决策

- SAVER命中率只使用物理CPU→GPU token，总体分子/分母可审计；不伪造warm归属。
- 访问延迟同时报告请求phase和四段tier成功任务分布，无样本为N/A。
- 单run ratio为N/A；正式吞吐使用vLLM serving Poisson trace、显式SLO和最大goodput。
- 有效上下文是固定请求长度下最大物理可复用KV工作集，以APC为GPU-only基线；活跃请求窗口扩展单独标N/A。
- 两类边界都用指数建区间和二分，仅在边界重复；旧线性单请求OOM sweep退役。吞吐固定greedy和输出长度，并对native/APC/LMCache分别生成配对增幅。

## 文件

- 指标与事件：`src/integration/vllm/metrics.py`、`offloading/metrics.py`、
  `offloading/ssd_tier.py`、`src/runtime/saver_bench.py`
- 搜索与编排：`src/runtime/competition_metrics.py`、
  `experiments/run_competition_metrics.py`
- LMCache基线：通过公开内部metrics API采集物理retrieve token和latency前后差值；
  它与vLLM APC token分账，并进入有效工作集边界。
- 聚焦测试：metrics、offloading metrics、competition metrics和runner测试。
- 长期说明：design、reproduction、advanced plan、实验指南、踩坑、analysis和progress。

## 验证

- `python -m pytest tests/test_saver -q`：`259 passed`。
- WSL Qwen3-1.7B smoke：5/5成功、exact；API cached=256、SAVER external=0；phase
  latency完整，未发生的SSD load/CPU→GPU latency为N/A；工件
  `tmp/metrics-remediation-wsl-final/`。
- `python src/runtime/saver_bench.py --expansion-sweep`在模型启动前明确拒绝旧方法。
- WSL LMCache smoke：5/5 exact，内部metrics计数器可采集；本次物理retrieve=0而
  API/APC cached=256，正式门禁按预期不会接受它作为LMCache命中证据。工件
  `tmp/metrics-remediation-lmcache-wsl-internal-api/`。

WSL结果只证明schema和功能采集，不作为正式性能证据。

## 证据限制与下一步

当前没有新的吞吐提升率或上下文扩展倍数。云端应先在clean commit上生成四模式完全
同配置功能结果；SAVER必须有三级物理门禁和SSD/CPU→GPU延迟样本。随后先用小范围
RPS和filler上限做diagnostic，确认SLO及prefix trace会触发SSD恢复，再运行正式搜索。
完整方法和命令见`docs/analysis/2026-07-15-competition-metrics-remediation.md`。
