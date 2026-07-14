# 策略数据合同与真实动作接线

## 范围与决定

- 将primary admission、CPU replacement、SSD backing/load和Ghost反馈统一到scheduler侧`SAVERPolicyCoordinator`。
- 固定`PolicySignals` / `SAVERDecision`合同；未知成本/APC使用`None`，不再伪造0。
- 内置store对已接纳完整块显式申请SSD backing；策略可明确请求CPU-only。SSD过滤不改变vLLM父任务完成和ref count释放。
- lookup miss不训练；只有真实ready/touch才产生access/reuse，只有物理逐出后的真实ready才产生ghost和权重更新。
- 增加默认关闭的单次SSD故障hook：ENOSPC、publish后index前故障、load commit前取消；不得用于性能配置。

长期接口说明见`docs/policy-contract.md`，稳定阶段摘要见`docs/progress/014-policy-data-contract.md`。

## 修改范围

- `src/integration/vllm/offloading/{policy,manager,spec,ssd_tier,metrics}.py`
- `src/saver/runtime/{admission,policy_engine}.py`
- `src/saver/{engine/eviction,scoring/features,scoring/ftrl_learner}.py`
- 对应策略、SSD、指标、runtime测试和设计/复现/计划文档。

## 本地验证

```bash
python -m pytest tests/test_saver -q
```

结果：232 passed。覆盖真实position/shared/dependency/complete/ref、scheduler recency时钟、未知成本、miss不训练、Ghost权重更新、fallback、SSD backing跳过/load拒绝、publish后reconcile和取消时staged all-or-nothing。

```bash
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-offload --wsl \
  --model Qwen/Qwen3-1.7B \
  --output-dir tmp/saver-policy-wsl-847745d
```

clean提交`847745d`：4/4 exact；GPU→CPU 109 blocks；SSD store 54 blocks；`policy_decisions.store.accepted=109`、SSD backing 109、fallback 0。feature summary中`is_complete`117/226、`recency_steps`120/226、dependency/position/CPU/SSD pressure均非零。`mlt_effective=wsl-safe-copy`，没有CPU→GPU/SSD→CPU恢复；reuse/shared/ghost为0是本workload未覆盖，不是策略收益结论。工件位于上述ignored本地目录并含manifest。

## 证据边界与下一步

- 当前是WSL/CPU侧单元和合同证据，不是原生vLLM服务证据，也不是策略收益证据。
- 下一步在clean原生Linux上先重跑off/auto strict三级回归，再运行`multi_round`功能工件；必须同时报告exact、demote/promote/external tokens、策略decision/feedback/feature/weight/fallback和原始工件。
- 正式LRU/ARC/策略消融仍暂缓；先确认新协调器没有破坏已通过的数据面和MLT。
