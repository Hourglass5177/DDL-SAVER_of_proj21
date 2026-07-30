# ljx 离线策略回放工作规划

日期：2026-07-30
负责人：ljx
开发基线：`origin/gzy@9ecc76a`
Stage 0 核心提交：`72a82300d261d863349bc704e3f37a881b08670f`

## 1. 当前状态

策略回放 Stage 0 已完成本地实现、测试和独立审计：

- `gzy = origin/gzy = 9ecc76a`；
- 工作树干净；
- 103 项相关测试、200 项核心全集通过；
- tester、auditor 结论均为 `NO-BLOCK`；
- 已具备策略无关 access stream、隔离的 oracle sidecar、LRU 基线、
  Belady oracle 上界、full/bounded 逻辑回放、decision trace、
  semantic SHA、成本 profile 和物理 source 对账工具。

正式实验输入尚未交付：

- 真实 Qwen3-4B Stage 0 物化工件；
- 完整 current-SAVER native reference snapshot；
- LRU/current-SAVER 逐 decision 重现资格；
- 完整 physical reconciliation 资格。

因此 ljx 可以立即实现纯离线 replacement adapter，但在正式工件和 reference snapshot
闭合前，不得声称策略超过 LRU，也不得形成任何原生性能结论。

## 2. 必读合同

开始编码前必须完整阅读：

1. `docs/policy-replay-contract.md`
2. `docs/analysis/2026-07-29-policy-replay-stage0.md`
3. `experiments/policy_replay/replay.py`
4. `experiments/policy_replay/contracts.py`

若本文与上述冻结合同冲突，以策略回放合同、Stage 0 实现报告和当前代码为准。

## 3. 工作目标

第一批交付三种确定、可审计、无未来信息泄漏的纯离线 CPU replacement adapter：

1. 精确 SIEVE；
2. 确定性 ARC；若采用按字节容量的变体，必须明确命名为 byte-aware ARC；
3. LHD-inspired value density。

同时完成策略注册、CLI 入口、逐 decision 输出、状态摘要、确定性测试和合同文档。

本阶段只评价逻辑 CPU replacement，不模拟完整 vLLM 并发服务，也不接入 SSD
admission/load/prefetch。

## 4. 稳定策略接口

接口位于 `experiments/policy_replay/replay.py`。策略只实现：

```python
class EvictionPolicy(Protocol):
    policy_id: str
    is_oracle_policy: bool

    def on_access(self, event: PolicyAccessEvent) -> None: ...

    def select_victims(
        self,
        context: EvictionContext,
    ) -> VictimDecision: ...

    def on_feedback(self, feedback: ReplayFeedback) -> None: ...
```

### 4.1 策略可见信息

`PolicyAccessEvent` 只提供：

- `event_seq`
- `arrival_offset_us`
- `logical_content_id`
- `token_start`
- `token_count`
- `expected_group_indices`
- `logical_bytes`

`EvictionContext` 只提供：

- `decision_seq`
- `event_seq`
- `required_free_bytes`
- `resident_set_hash`
- 完整安全候选 `candidates`
- `candidate_window_truncated`

候选可见字段仅包括 logical ID、bytes、token count、KV group、最近访问序号和访问次数。

### 4.2 禁止访问的信息

普通策略不得读取或推断：

- request ID、scenario、state、session、tenant、prefix lineage；
- next-use、未来 fanout、reuse-before-eviction、Belady victim；
- CPU-primary、SSD-promotion、job ID、flight generation；
- 实际 TTFT/E2E、HTTP完成状态和输出正确性；
- payload、allocator、ref count、异步任务或物理slot。

oracle sidecar 只能由显式 `BeladyPolicy` 使用。

## 5. 建议代码组织

新增独立策略模块，避免继续扩大 `replay.py`：

```text
experiments/policy_replay/
├── policies.py          # 策略实现与工厂
├── replay.py            # resident、容量、执行、feedback与fallback所有者
├── contracts.py         # 冻结工件合同
└── __main__.py          # CLI注册
```

若三个策略继续增长，可进一步拆分为：

```text
experiments/policy_replay/policies/
├── __init__.py
├── sieve.py
├── arc.py
└── value_density.py
```

第一批不修改五类 Stage 0 工件 schema。确需扩展合同必须先单独审计，不能由策略实现顺带修改。

## 6. 分阶段实施

### P0：策略公共框架与测试向量

目标：

- 建立策略工厂和版本化 `policy_id`；
- 冻结人工访问序列和预期 victim 序列；
- 为 CLI 增加 `sieve`、`arc` 和 `value-density`；
- value-density 只加载经过 `validate_cost_profile()` 验证的成本文件；
- 保持现有 LRU、Belady 和 current-SAVER fail-closed 行为不变。

建议 policy ID：

```text
sieve-exact.v1
arc-byte-aware.v1
lhd-inspired-value-density.v1
```

### P1：精确 SIEVE

SIEVE 是第一优先级，实现必须符合以下语义：

- 使用 FIFO 队列、hand 和每对象一个 visited bit；
- 命中只把 visited 置为 1，不移动对象；
- 驱逐扫描遇到 visited=1 的对象时清零并跳过；
- 从 visited=0 的对象开始选择 victim；
- 持续选择，直到释放的 bytes 不小于 `required_free_bytes`；
- 只返回 `EvictionContext.candidates` 中的安全对象；
- bounded窗口截断时不得越过候选窗口访问其他resident；
- `on_feedback` 只在成功 `evict` 或 `miss_insert` 后提交对应状态变化；
- 异常、重复、非法或释放不足的选择由框架稳定回退 LRU。

逐 decision 输出：

- victim ID；
- visited状态或scan rank；
- scan steps；
-稳定reason；
- canonical policy state digest。

### P2：确定性 ARC

实现 T1/T2/B1/B2 和自适应目标 `p`，并明确处理以下问题：

- replay容量以bytes计，不假设对象等长；
- ghost list只保留元数据，不计resident容量；
- 状态变化以成功feedback为准；
- 候选窗口可能不包含ARC理想victim；
- 理想victim不在安全候选中时，只能选择候选内的确定性结果并记录稳定reason；
- 不得直接导入生产路径现有ARC实现；
- 不得让策略自己修改replay拥有的resident集合。

如果实现不是标准等长对象ARC，文档、类名和`policy_id`都必须明确写为byte-aware变体。

### P3：LHD-inspired value density

当前候选只能称为 LHD-inspired value density，不得宣称完整复现LHD。

建议目标：

```text
value_density =
estimated_reuse_probability
× estimated_avoidable_recompute_us
÷ (logical_bytes × estimated_residence)
```

允许使用：

- 截止当前decision的access count和recency；
- token count和logical bytes；
- 当前以前的成功feedback；
- 已校验且身份匹配的成本profile。

规则：

- 已发生的SSD store成本是沉没成本，不提高CPU victim的保留价值；
- 未知成本保持`None`或进入明确的保守路径，不能伪造为0；
- 不使用next-use、未来fanout、reuse intent或场景标签；
- score必须有限、确定且可解释；
- 相同输入、配置和成本profile生成相同semantic SHA。

## 7. Decision输出合同

每次`select_victims()`返回：

```python
VictimDecision(
    logical_content_ids=(...),
    candidate_scores={...},
    reason="stable_reason_code",
    policy_state_digest="...",
)
```

要求：

- victim不重复且全部来自安全候选；
-释放bytes满足`required_free_bytes`；
- SIEVE可输出visited/scan rank，不虚构效用分数；
- ARC可输出list类别和候选rank；
- value-density输出实际密度分数；
- state digest使用排序key的canonical状态投影；
- state digest不得包含运行时钟或对象地址；
- `decision_cpu_ns`可以变化，但不进入`decision_semantic_sha256`。

## 8. 测试矩阵

建议新增独立策略回放测试文件，至少覆盖：

### SIEVE

1. 命中不移动对象；
2. 命中设置visited；
3. 扫描时清除visited并跳过；
4. hand循环和队列删除；
5. 多victim释放足够bytes；
6. bounded候选窗口截断；
7. 重复运行victim序列一致。

### ARC

1. T1/T2命中迁移；
2. B1/B2 ghost命中；
3. `p`确定性调整；
4. ghost元数据不计resident容量；
5. 不等长对象的byte容量；
6. 理想victim不在bounded窗口内；
7. eviction失败时不错误提交状态。

### Value density

1. 有效成本profile；
2. 缺样本保持`None`；
3. 身份不匹配fail closed；
4. score有限且排序确定；
5. 沉没store成本不提高保留价值；
6. 不可访问oracle和analysis metadata。

### 公共合同

1. 重复、越界或释放不足选择稳定回退LRU；
2. policy异常稳定回退LRU；
3. `logical_full_resident`与`logical_production_bounded`身份不混合；
4. decision trace通过`validate_decision_trace()`；
5. 重复回放semantic SHA一致；
6. `decision_cpu_ns`变化不改变semantic SHA；
7. LRU与Belady既有测试不回归；
8. current-SAVER snapshot仍在证据不足时fail closed。

## 9. 验证命令

每个提交至少运行：

```bash
python -m pytest <policy-replay相关测试> -q
python -m pytest tests/test_saver -q
python scripts/check_module_boundaries.py
python scripts/check_repository_hygiene.py
python -m compileall -q experiments/policy_replay tests
python -m experiments.policy_replay --help
git diff --check
```

测试报告必须记录：

- 精确commit；
-Python版本和依赖；
- 命令与通过项数量；
- 两种replay mode；
- policy ID和配置；
- 输入工件SHA；
- decision semantic SHA；
- 已知限制。

## 10. 建议提交顺序

保持提交小、可审计、可独立回退：

1. `test(policy-replay): freeze adapter conformance vectors`
2. `feat(policy-replay): add exact deterministic SIEVE adapter`
3. `feat(policy-replay): add byte-aware ARC adapter`
4. `feat(policy-replay): add LHD-inspired value-density adapter`
5. `feat(policy-replay): expose offline policies through CLI`
6. `docs(policy-replay): document adapter semantics and limits`

不要把三个策略、CLI、测试和文档压成一个大提交。

## 11. 第一批完成定义

只有以下条件全部满足，第一批工作才算完成：

- 三种adapter均只使用冻结接口；
- SIEVE语义与原算法一致；
- ARC变体和容量语义明确；
- value-density无未来信息泄漏；
- CLI可选择三种策略；
- full/bounded两种模式均可运行；
- 每次decision输出victim、score/rank、reason和state digest；
- 非法结果稳定回退LRU；
- 相同输入semantic SHA一致；
- 新增测试、200项核心全集和静态门禁全部通过；
- 未修改生产默认、SSD或数据面；
- 文档明确所有结果仅为离线逻辑回放。

## 12. 禁止事项

第一批工作不得修改：

- `src/integration/vllm/offloading/manager.py`
- `src/integration/vllm/offloading/ssd_tier.py`
- payload、allocator、ref count和异步任务；
- promotion、backing和MLT；
- 生产`policy_mode`或默认策略；
- native runner和正式指标定义。

第一批也不得：

- 将oracle sidecar传给普通策略；
- 开始W-TinyLFU或expert mixer；
- 运行原生性能A/B；
- 启动goodput、容量、8192或最终矩阵；
- 声称改善物理命中、TTFT、吞吐或有效上下文；
- 用离线logical hit冒充SAVER external hit或GPU恢复。

## 13. 正式工件交付后的下一阶段

gzy后续提供真实Qwen3-4B access/oracle工件和完整current-SAVER reference snapshot后，先执行：

1. 工件身份、tokenizer、geometry和SHA验证；
2. LRU逐decision重现；
3. current-SAVER snapshot逐decision重现；
4. logical/native key与完整KV group映射；
5. prepared/completed、source和SSD flight物理对账。

上述资格全部通过后，才允许在相同输入上比较：

1. LRU；
2. ARC；
3. current SAVER；
4. 精确 SIEVE；
5. Belady上界；
6. LHD-inspired value density。

该比较仍只形成离线候选结论。只有候选同时改善连续eligible reuse tokens、净saved-compute，
且策略CPU成本明显小于预期收益后，才另行评审一次固定原生A/B。任何资格失败立即停在合同层。
