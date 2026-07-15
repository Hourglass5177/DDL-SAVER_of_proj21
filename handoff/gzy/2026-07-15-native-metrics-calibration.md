# 2026-07-15 原生四项指标闭环交接

## Scope

从`edde41d`开始校准四项比赛指标，修复promotion活锁、容量工件生命周期、整工作集
容量口径和不稳定边界确认。正式goodput证据commit为`e37f359`，正式容量证据commit为
`81d9e70`；详细结论见`docs/analysis/2026-07-15-native-metrics-calibration.md`。

## 关键决策

- goodput固定ctx=2048、out=32、32 prompts、16 prefixes、TTFT 1000 ms、E2E 5000 ms、
  99% SLO成功率、0.90跟载率；结果后未放宽。
- SAVER正式压力使用CPU 1 GiB、SSD 4 GiB；4 GiB CPU点不发生SSD promote，不能替代。
- 容量使用`working_set_reuse`回放整个唯一前缀集合，逐请求最小命中覆盖率至少95%，
  全部pairwise exact；right-censored只报下界。
- 边界候选确认失败时回退确认次高通过点，不把不稳定点或重算写成容量。
- SAVER point SSD payload默认清理，结果、raw metrics、日志和清理marker保留。

## 验证结果

- 本地：`python -m pytest tests/test_saver -q`，`271 passed`。
- 云端：同命令，clean `81d9e70`，`271 passed`。
- 当前资格：SAVER三级/MLT双向exact；LMCache physical retrieve exact；APC cached token
  exact；native显式无APC。
- goodput：SAVER在0.125 RPS仍失败固定SLO；LMCache/APC/native最大可持续RPS为
  2.5/3.0/2.5。
- 容量：SAVER/LMCache/APC均为7 prefixes / 11038 tokens，8 / 12717失败，边界3/3
  确认，扩展倍数均1.0x。

## 代表命令

功能资格先分别运行`src/runtime/saver_bench.py`。正式容量入口：

```bash
python experiments/run_competition_metrics.py \
  --phase capacity --model Qwen/Qwen3-4B --model-path /actual/model/snapshot \
  --output-root /run-scoped/output --modes saver-offload,lmcache-cpu,apc \
  --gate-result saver-offload=/gate/saver/single_result.json \
  --gate-result lmcache-cpu=/gate/lmcache/single_result.json \
  --gate-result apc=/gate/apc/single_result.json \
  --capacity-baseline apc --context-len 2048 --output-len 32 \
  --gpu-memory-utilization 0.40 --cpu-gb 1 --ssd-gb 4 \
  --start-fillers 1 --max-fillers 16 --capacity-confirmations 3 \
  --capacity-hit-fraction 0.95
```

## 工件

- `/root/autodl-tmp/proj21/tmp/codex-competition-e37f359-20260715/`
- `/root/autodl-tmp/proj21/tmp/codex-capacity-81d9e70-20260715/`
- 两个目录均有`MANIFEST.sha256`。容量根目录356个文件，goodput根目录170个文件。
- 原始工件留在云端，不提交Git；9个正式SAVER容量点的SSD payload均已删除并有marker。

## 限制与风险

- 单卡、单模型、单seed；还不是跨模型或多GPU结论。
- 当前SAVER没有可报告的正goodput增幅，稳定工作集扩展只有1.0x。
- 0.125 RPS点SSD store batch均值约6.60 s、最大约19.27 s，是当前P0性能阻塞。
- external层在8-prefix以上出现请求级0命中，策略与冷层事务都需要优化。

## 下一步

先对SSD store/fsync/queue/eviction/load做分段时序，随后由ljx优化准入、驱逐、加载与
在线策略。每次修改只复跑SAVER 8-prefix和0.125 RPS两个痛点；两者稳定改善后再扩大
正式矩阵、模型适配、压缩或消融。
