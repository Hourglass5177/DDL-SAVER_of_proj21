# 2026-07-15 原生竞赛指标校准与promotion活锁修复

## Scope

执行四项比赛指标的功能资格和最小负载校准，诊断并修复正式goodput首点暴露的并发
SSD promotion活锁。起点`edde41d`，修复commit `4785494`。

## 决策与修改

- 固定Qwen3-4B、ctx=2048、out=32、16 prefixes、TTFT SLO 1000 ms、E2E SLO
  5000 ms、99% SLO成功率和0.90跟载率；结果出来后没有调整SLO。
- 4 GiB CPU不会触发SSD promote，正式SAVER资源点使用1 GiB CPU和4 GiB SSD。
- 多请求promotion工作集超过CPU池会互相驱逐并活锁。`SAVERTieringOffloadingManager`
  新增单owner promotion、竞争请求重算和30秒无进展重算；fallback不计命中。
- `promotion_stall_timeout_s`是正数配置，默认30秒。

## 验证与工件

- 本地：`conda run -n proj21-vllm python -m pytest tests/test_saver -q`，263 passed。
- 云端：`/root/miniconda3/envs/proj21-vllm/bin/python -m pytest tests/test_saver -q`，
  263 passed，clean `4785494`。
- `edde41d`四模式资格全部通过；工件：
  `/root/autodl-tmp/proj21/tmp/codex-competition-edde41d-20260715/`。
- 修复后复现命令使用`run_competition_metrics.py --phase throughput --diagnostic`，
  `--modes saver-offload --context-len 2048 --output-len 32 --cpu-gb 1 --ssd-gb 4
  --num-prompts 32 --num-prefixes 16 --ttft-slo-ms 1000 --e2e-slo-ms 5000
  --start-rps 1 --max-rps 1`。结果32/32完成、零错误、SLO 93.75%、
  demote=1304、promote=353、external=1952；工件：
  `/root/autodl-tmp/proj21/tmp/codex-competition-4785494-20260715/`。

修复前失败点完成629个SSD load batch却产生92004次lookup并长期保留4个deferred请求，
证明是promotion thrash而非SSD失败。详细证据与解释见
`docs/analysis/2026-07-15-native-metrics-calibration.md`。

## 未完成与下一步

`0.5 RPS`点运行中云实例入口关闭并变为`Connection refused`，未确认完整工件；没有新的
正式吞吐增幅或有效工作集倍数。由于commit变化，云端恢复后必须先在clean `4785494`
重跑四模式资格，再从SAVER 0.5至1.0边界继续，最后执行其他模式和容量搜索。先核对
runner登记进程和断线工件，禁止全局清理或把断线点标成通过。

