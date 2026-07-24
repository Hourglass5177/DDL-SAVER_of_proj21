# Trace工件合同

本目录只保存合同说明，不提交大型请求文件。生成结果放run-scoped `tmp/`，全部connector复用
同一只读`requests.jsonl`和`manifest.json`。

## 当前状态

当前`--trace-version v2`具备身份、token-LCP、arrival、phase、tenant、逐请求digest、资源
归属和结构coverage合同；它**只是结构/连通性候选，不是已冻结的决赛正式长trace**。

现有480请求布局为6个场景标签 × 5个phase × 16个角色，但六类场景主要复用同一A→B→A
角色模板。首次低压力online/LRU配对的物理迁移和命中完全相同，说明它尚不足以证明在线适应
收益。现有工件SHA不得写成最终trace身份。

## 必须保留的工件字段

JSONL逐请求至少包含：

- request、scenario、phase、session、tenant和prefix group；
- prompt、output tokens、arrival offset和采样参数；
- tokenizer实测token数、prefix SHA和验证组；
- 内容来源和场景角色。

manifest至少包含：

- schema、生成commit、seed、tokenizer身份和内容来源；
- JSONL SHA256、arrival offset SHA256和完整profile；
- prefix文本/SHA catalog、按group计算的token-ID LCP；
- `reported_prefix_tokens`、`prompt_lcp_tokens`和LCP token SHA；
- 场景/phase/角色/tenant coverage。

runner必须重新加载目标模型tokenizer，复核tokenizer身份、prompt长度、prefix catalog和全部
group LCP。字符串前缀、相同seed或相同参数不能替代工件身份。

## 下一版场景合同

六类场景需要不同状态机：

| 场景 | 必须表达 |
|---|---|
| RAG | 热点文档迁移、相似查询共享、一次性文档噪声 |
| 多轮对话 | 会话内回访、会话隔离、旧轮次再激活 |
| Agent | 工具分支、失败重试、共享系统前缀、分支回归 |
| 代码扫描 | 仓库/目录层级局部性、跨文件依赖、扫描顺序变化 |
| 多租户 | 租户隔离、热点干扰、公平性、冷热租户切换 |
| 冷热迁移 | A→B→A、变速到达、容量压力、旧热集回访 |

还必须同时提供低压力guardrail和受控working-set压力。压力不能靠极端小池、错误启动容量或
无收益SSD I/O人为制造优势。

## 生成和使用

```bash
python experiments/generate_adaptive_trace.py \
  --model-path /path/to/local-model \
  --output-dir tmp/adaptive-trace-v2 \
  --trace-version v2 \
  --context-len 4096 \
  --suffix-len 128 \
  --output-len 32 \
  --request-rate 2 \
  --arrival-profile high_burst \
  --seed 42
```

开发就绪前只允许`connectivity-only`或明确的diagnostic：

- 固定JSONL、manifest和arrival offsets；
- 验证request ID、prompt SHA、LCP、phase/session/tenant、输出和资源；
- 不搜索RPS、容量或总体胜负；
- 不把发生的外部恢复写成正式goodput。

正式策略配对前，少量校准必须观察到online/LRU可解释的动作及物理结果差异。仍只有权重差异
时返回设计，不能通过增加seed或运行矩阵绕过。

跨模式trace SHA、arrival SHA、请求数、tokenizer或coverage不一致时结果无效。生成器只使用
本地tokenizer，不在测试中静默下载。
