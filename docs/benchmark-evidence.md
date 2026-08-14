# 正式 benchmark 证据合同

业务 benchmark 的结论必须同时绑定“运行了什么”和“结果目录里实际留下了什么”。路径、命令行文字、
自报的 point ID 或策略名都不能单独作为证据。

## 注册对象

- workload 由 tokenizer 后的精确 token ID、vLLM 0.23.0 APC block chain、LoRA/cache salt、全局到达顺序、
  scored windows 和完整 data plane 共同确定；高基数 block frequency 可落盘到 SQLite，不能因内存限制抽样。
- policy 只能从 `lru`、`regret2_two`、`regret2_three` 注册表按 ID 选择。每个 ID 唯一确定完整专家名单、
  loss/selection semantics、ERC 模式、risk budget 与 prefix-closure 模式；正式入口不接受自由覆盖。
- native profile 绑定模型内容、路由、vLLM/torch/Python、GPU 与 cache geometry、并发、表示、服务参数和
  run-scoped storage 配置。三臂比较只允许 policy arm 不同，公共数据面必须逐字段相同。
  到达过程由 trace 中逐请求的全局 offset 与 manifest client contract 唯一确定，不存在可覆盖的
  `request_rate`。

这些对象使用 canonical JSON SHA-256 digest，并写入 `NativeEvidenceBinding`。原始 trace、manifest、模型和
执行字节另存为 input snapshot；resume 时重新计算，而不是信任结果里的旧摘要。

## 结果内容封印

正式结果至少包含非空的 `requests.jsonl`、`events/` 和 `server.log`；存在 probe、isolation 或 shadow
工件时一并封印。封印覆盖 `result.json` 的语义 payload 和结果根目录下除 `ssd/` 外的全部常规文件，使用
相对路径身份，因此整个结果目录可搬迁。

实现通过 descriptor-relative、`O_NOFOLLOW` 的稳定双遍扫描拒绝 symlink、特殊文件、遍历过程中新增、
删除或修改的工件。`ssd/` 是可丢弃的运行状态，不是测量证据。

内容封印是无密钥完整性校验，不是签名。能同时替换工件和 seal 的主体可以重新计算摘要；正式 CI 或发布
流程应在结果目录之外固定 expected seal digest，作为执行真实性的 trust anchor。

## 当前接线状态

身份、三臂注册和内容封印的独立单元合同已经通过。`native_runner` 尚在迁移到注册式 v3 入口；迁移完成前，
旧自由参数命令产生的结果不能进入新的 8+2 分情境报告。
