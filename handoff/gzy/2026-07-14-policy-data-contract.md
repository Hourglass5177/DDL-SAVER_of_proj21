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

## 原生验收

clean提交`60426bc`在本次原生Linux实例完成：

- 单元测试`232 passed`。
- `auto` strict：17/17 exact，双向MLT 202/8 blocks，SSD demote/promote 202/8，128 external tokens，门禁全通过。
- `multi_round`：84/84 exact，2132 evictions、712 Ghost hits、712 FTRL updates，核心访问/复用/完整性/时序/tier信号非零，fallback 0。
- 三个定点SSD故障：ENOSPC失败块未计完成；publish后index前错误由后续重试对账；load commit前取消为0块完成并在后续重试恢复。三次最终均exact。

完整命令、实际环境、指标、工件路径和限制见`docs/analysis/2026-07-14-native-policy-and-fault-gates.md`。

## 证据边界与下一步

- 当前证明单卡Qwen3-4B/BF16主路径、策略闭环和三种定点故障语义，不是策略或MLT性能收益证据。
- shared特征仍需并发共享workload；APC/recompute成本仍无可信来源；多模型、多group、多GPU/TP/PP和真实crash/short-write/长压未覆盖。
- 数据/策略合同可供ljx开始策略实现，但不得直接修改payload、索引、ref count或vLLM生命周期。正式消融在上述信号和系统矩阵补齐后再做。
