# 2026-07-16 SSD热路径与固定负载交接

## Scope

- 完成SSD `run`/`restart`语义、批量索引、独立读写回压及metrics schema 3。
- 修复有效工作集reference边界和确认次数语义。
- 在原生Linux完成严格功能、容量定点和四模式固定2 RPS诊断。

## Commits

- 起点：`6eadf08`
- `b6eccb9`：SSD事务与回压路径
- `c929310`：SSD指标证据链
- `bdd5851`：工作集恢复reference边界
- `cb5c30e`：边界确认次数

## Validation

- 本地：`python -m pytest tests/test_saver -q`，`285 passed`。
- 云端：相同命令，`285 passed in 17.50s`。
- 原生三级：`restart`与`run`均exact、MLT effective、SSD双向I/O、external tokens非零。
- 容量定点：8/8 exact，工作集`12717` tokens，最小物理覆盖率`0.9892`；仅为下界。
- 固定负载：`run_competition_metrics.py --phase throughput`，2048 context、2 RPS、64请求、16前缀，SAVER/LMCache/APC/native同一trace和资源预算。

完整参数保存在各根目录`competition_metrics.json`和子运行`command.json`，长期结论见`docs/analysis/2026-07-16-ssd-hotpath-and-goodput.md`。

关键复现命令如下；`$MODEL`为报告所列Qwen3-4B本地revision，`$OUT`依次为下方三个工件根目录：

```bash
conda run -n proj21-vllm python src/runtime/saver_bench.py \
  --config configs/benchmark.yaml --connector-mode saver-offload \
  --workload tier_stress --model Qwen/Qwen3-4B --model-path "$MODEL" \
  --served-model-name qwen3-4b --context-len 2048 --max-model-len 4096 \
  --gpu-memory-utilization 0.40 --max-num-seqs 16 --output-len 16 \
  --lmcache-cpu-gb 0.25 --saver-ssd-gb 2 --saver-ssd-root "$OUT/restart-ssd" \
  --mlt-mode auto --require-mlt-roundtrip --seed 42 --port 24820 \
  --output-dir "$OUT/restart"

conda run -n proj21-vllm python experiments/run_competition_metrics.py \
  --phase capacity --config configs/benchmark.yaml --model Qwen/Qwen3-4B \
  --model-path "$MODEL" --served-model-name qwen3-4b --output-root "$OUT" \
  --modes saver-offload --diagnostic --context-len 2048 --suffix-len 128 \
  --output-len 16 --max-model-len 4096 --gpu-memory-utilization 0.40 \
  --max-num-seqs 16 --cpu-gb 0.25 --ssd-gb 2 --mlt-mode auto \
  --port-base 24860 --point-timeout-s 900 --start-fillers 8 --max-fillers 8 \
  --capacity-confirmations 1 --capacity-baseline saver-offload

conda run -n proj21-vllm python experiments/run_competition_metrics.py \
  --phase throughput --config configs/benchmark.yaml --model Qwen/Qwen3-4B \
  --model-path "$MODEL" --served-model-name qwen3-4b --output-root "$OUT" \
  --modes saver-offload,lmcache-cpu,apc,native --diagnostic \
  --context-len 2048 --suffix-len 128 --output-len 32 --max-model-len 4096 \
  --gpu-memory-utilization 0.40 --max-num-seqs 16 --max-concurrency 16 \
  --cpu-gb 2 --ssd-gb 4 --mlt-mode auto --port-base 24900 \
  --point-timeout-s 900 --settle-seconds 2 --num-prompts 64 --num-warmups 4 \
  --num-prefixes 16 --ttft-slo-ms 1000 --e2e-slo-ms 5000 \
  --slo-success-fraction 0.99 --min-achieved-fraction 0.90 \
  --start-rps 2 --max-rps 2 --throughput-confirmations 1 \
  --throughput-baseline lmcache-cpu
```

## Artifacts

- `/root/autodl-tmp/proj21/tmp/codex-ssd-v3-final-20260716-190307/`，根`MANIFEST.sha256`共526项。
- `/root/autodl-tmp/proj21/tmp/codex-capacity-boundary-20260716-191455/`，30项。
- `/root/autodl-tmp/proj21/tmp/codex-fixed-goodput-20260716-192251/`，23项。

## Decision

功能正确性门禁通过，但性能没有解决。2 RPS诊断中SAVER为`1.391 RPS`，LMCache-cpu为`1.946 RPS`；主要成本是全量SSD backing、checksum/encode和队列等待。禁止通过关闭三级路径、降低命中门禁或直接删除demote-before-drop语义来优化数字。

## Next

1. ljx实现cost-aware backing/admission，优先减少低价值预写，消费现有读写队列、pending bytes及store/load成本信号。
2. gzy/Codex评审延迟demote与checksum格式兼容方案。
3. 修改后只重跑相同2 RPS固定点；达到相对LMCache-cpu 5%不劣于门槛后再扩展正式矩阵。

限制：本轮固定负载单次运行、容量右删失，不能作为正式收益或容量倍数结论。
