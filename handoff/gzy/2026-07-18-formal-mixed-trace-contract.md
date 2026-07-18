# Formal mixed trace 合同收紧（待本轮提交）

## 范围与决策

- 起点：`42af7dd`；本记录对应随后一个待推送的最小合同提交。
- 旧的16请求`mixed` trace保留为`--diagnostic`：它只用于custom loader、数组对齐、资源归属、
  策略事件关联和逐请求正确性，不能进入goodput或性能结论。
- 正式`mixed`改为显式80请求：5个工程场景 × `cold_start`/`learn`/`shift`/`adapt` × 4角色
  （首次主请求、同prompt重放、同prefix不同tail、phase控制）。这替代了旧的隐式取模轮换。
- 语义合同：cold/learn为A，shift为B，adapt主请求重放B并以control回归A。多租户A由tenant-0
  所有、B由tenant-1所有，A-return回到tenant-0；配对和共享prefix不得跨tenant。
- formal runner只接受预先物化的`--trace-path`，并拒绝非80条、coverage不完整、manifest重算
  不一致、旧JSONL缺formal字段或缺prefix catalog的mixed trace。`--diagnostic`不受该formal
  coverage门禁阻断。

## 工件完整性

- JSONL每条记录`workload_role`和`prefix_sha256`；manifest写入去重的`prefix_catalog`
  （group→文本与SHA256）及逐cell coverage。
- formal加载时除核验JSONL SHA256外，还重算coverage，并逐条确认prompt以catalog中的原始prefix
  开头；不能只依赖`prefix_group`元数据。
- 代码评审发现并补齐三类可绕过错误：validation first/repeat角色与pair基数、multi-tenant
  A/B owner关系、旧schema缺字段的未分类异常；后续又补了shared-tail只凭元数据和catalog非对象
  的失败路径。

## 本地验证

| 类别 | 命令/工件 | 结果与边界 |
|---|---|---|
| 聚焦与完整单测 | `python -m pytest tests/test_saver -q` | `373 passed in 10.71s`。覆盖80条逐cell、A/B、tenant隔离、旧trace diagnostic、字段/角色/owner/prefix/catalog篡改拒绝；仅是本地代码合同。 |
| 离线 tokenizer/loader | `tmp/formal-mixed-80-local-loader-v3-20260718/` | 本地Qwen3-1.7B tokenizer物化512-token、80条trace并重载：SHA256 `4519997986115a4466638df6e0f68d2a8240ea57d1180701b087c889a541e6f8`，generator v3，25个prefix catalog group、20个exact pair、20个shared-tail，coverage一致。未启动vLLM服务。 |
| 格式 | `git diff --check` | 通过。 |

## 证据限制

- 本机只有用于离线tokenizer的本地模型材料；以上不是native Linux vLLM服务、SSD恢复、资源归属或性能证据。
- 尚未运行新的80请求原生Linux诊断；因此不能声称SAVER不弱于native/LMCache、吞吐提升、三级性能或策略收益。
- 旧的16请求2048/4096诊断仍显示achieved/offered低于0.9，正式goodput无效；此合同修改不降低该门槛。

## 下一步

1. 审核本提交后正常推送`gzy`，在隔离的原生Linux worktree物化同一80请求trace。
2. 先做一次零warmup的80请求`--diagnostic`，只检查custom replay、逐请求数组/输出、资源窗口、
   策略动作绑定与新trace coverage；保存run-scoped原始工件。
3. 若诊断通过，先定位native与SAVER共同的achieved/offered不足，不能降低门槛或进入完整矩阵；
   只有功能、正确性和正式goodput都通过后才做少量配对性能点。
