# 2026-07-13 系统审计与本地整改交接

> **后续证据更正**：本条WSL命令当时没有把`--model`传入WSL服务wrapper，EngineCore实际加载默认Qwen3-0.6B，因此下文“Qwen3-1.7B 18/18”模型标签失效。该运行仍可作为旧代码路径诊断，当前实际1.7B和三级链路证据见`2026-07-13-data-first-remediation.md`。

## 范围与提交

- 首版完整审计已单独提交并推送：`a35b55e docs: add system audit and remediation plan`。
- 当前整改以 `docs/analysis/2026-07-13-system-audit.md` 为任务源，源码与测试提交为`fc982d6 fix: remediate cache correctness and evidence paths`；文档提交随本次推送发布。
- 稳定阶段总结见 `docs/progress/011-system-audit-remediation.md`。

## 主要完成项

- 修复 movement queue 拒绝/过期、stale generation、partial payload、load admission fallback、packed capacity/version 和“候选即Ghost”等控制面事务问题。
- store planner 分离物理 block ID 与逻辑 block index；scheduler/worker 统一规范 token-content key；禁止全局 last-token 跨请求加载。
- Ghost 只在真实逐出后提交；负熵正则 FTRL 只消费新增、分位置组的事件；coordinator 更新真实 access count/last access。
- SSD index v2 可恢复 block ID、allocation counter 和 manager ledger；实现 live compaction、原子 index 和 I/O fail-closed。
- metrics 使用独立 run ID/path 和原子 dump；completion token 取 API usage；取消 TTFT 假命中和单配伪上下文扩展；增加进程树采样。
- connector 对 vLLM 多进程 fail-fast；manifest 不再冒充 payload；unknown model fail-fast；GPU cleanup 仅处理登记的自有进程组。
- 新增 `third_party/README.md` 和 LMCache Apache-2.0 许可证副本。

## 验证

```bash
python -m pytest -q
python -m compileall -q src
SAVER_LOAD_VERIFY=1 python src/runtime/saver_bench.py \
  --smoke --connector-mode saver-v2 --wsl \
  --model Qwen/Qwen3-1.7B \
  --output-dir tmp/saver_bench/audit-remediation-wsl-verified
```

- 全量单元测试：165 passed。
- WSL2、RTX 4060 Laptop 8GB、Qwen3-1.7B：18/18 success，0 errors，`exact_match=true`。
- 真实外部路径：`load_count=7`、`load_hit_count=7`、`external_hit_tokens=112`，`.pt` 增量0。
- `cache_hit_metric_source=saver_external_hit_tokens`，`completion_token_estimate_count=0`；本次completion计数全部来自API usage。
- 最终本地metrics run ID为`1783875631404064455-p81875-port18910`，原子dump位于忽略目录`tmp/saver_metrics/runs/`；后续runner会把请求run ID和实际读取到的metrics run ID同时写入结果config。
- WSL按进程GPU显存记账不可用，工件标记 `unavailable-no-matched-process`；0MB不能解释为真实峰值。
- 中间两次失败很重要：第一次发生跨请求错误KV回填并导致exact mismatch；第二次安全重算但external load为0。最终结果来自规范key和逻辑block位置修复之后。

## 尚未关闭

- AutoDL原生Linux：SAVER-first功能门禁、MLT H2D/D2H、SSD/NVMe长压、APC-first正式矩阵、三次重复、系统开销和expansion sweep。
- 策略：shared/ref/dependency/finished特征仍不完整；Admission与Ghost/FTRL收益需公平消融，不能仅凭计数宣称优于LRU。
- SSD：已恢复allocator/manager ledger，但catalog持久化、checksum和崩溃一致性还不是生产级。
- 合规：第三方和AI仓库文档已补；最终设计、PPT、视频和提交记录仍需团队统一复核。
- 历史14.6%、7.2%只可标为历史端到端观测；98%/99%是TTFT estimated reuse，不是物理cache hit。

## 下一步顺序

1. 在AutoDL checkout最终整改提交，先跑全量测试和SAVER-first smoke。
2. 验证SSD真实demote/promote、MLT同步路径、exact match和run-scoped metrics。
3. 跑APC-first SAVER/LMCache/native正式矩阵及重复实验。
4. 跑策略、MLT、压缩消融和上下文扩展sweep。
5. 只用带commit、run ID、环境和原始工件的新结果更新决赛表格/PPT。
