# 开发计划

日期：2026-06-28　　|　　85 passed

## 当前原则

SAVER-on-LMCache主线：LMCache提供存储管线（数据面），SAVER提供策略引擎（控制面）。核心差异化：Ghost+FTRL在线学习驱逐、三级全链路、KV Cache压缩、可解释8维评分、8种workload含3种对抗模式。

## P0：核心系统 ✅

- `python -m pytest -q`：85 passed
- **驱逐管线全面修复**：coordinator用SAVERCatalog替代TieredStorageManager，消除双账本
- **Ghost+FTRL闭环**：ghost=8, FTRL=8 per config，block级驱逐聚合
- **三级全链路**：GPU→CPU驱逐 + CPU→SSD降级均已触发验证
- **32MB CPU pool**（精简式）强制频繁驱逐
- exact_match=true（全部配置）
- **multi_layer_kv_transfer**：独立CUDA round-trip通过(3/3)，WSL2自动关闭，AutoDL原生Linux自动启用

## P0.5：KV Cache压缩 ✅

队友沈茜琳开发。已接入save/load管线。

- 4种量化方法：per_tensor / per_channel / per_token / kivi_asymmetric
- 3种精度：8-bit / 4-bit / 2-bit
- 4种预设：per_tensor / kivi(默认) / aggressive / fast
- 端到端验证：exact_match=true，冷TTFT仅+4%开销
- 46个专项测试 + bench_compression_speed.py全量speed/quality benchmark

## P1：Benchmark ✅

- **8种workload**：prefix_reuse / tier_stress / prefix_bomb / anchor_loop / multi_round / prefix_fork / recency_trap / hot_prefix_then_noise
- **15段手写技术filler**（精简式）替换机械重复文本
- **Qwen3 tokenizer精确计量**（精简式）替换字符÷4估算
- 3种对抗式对抗模式
- 矩阵GPU清理修复（进程树保护，多配0 crash）
- 全部比赛指标采集 + 绝对指标报告
- `--compression` flag + 4种preset
- `experiments/EXPERIMENT_GUIDE.md` 完整实验操作手册

## P2：团队协作 ✅

- **李金轩加载策略**：已合并（ghost语义修复、pin同步、条件APC、线程安全、batch transfer）
- **沈茜琳压缩模块**：已合并并接入管线
- **高致远系统主线**：驱逐管线、benchmark、GPU copy adapter、MLT内核改进

## P3：消融实验（待队友策略层完全稳定后）

```
基准: multi_round, ctx=4096, gpu=0.45
变体: Ghost+FTRL关 / 准入门控关 / 强制驱逐关 / 纯LRU / 压缩关
```

## P4：比赛材料（进行中）

- ✅ LMCache baseline 验证通过（native 22/22, lmcache-cpu 22/22 + multi_round 106/106）
- ⬜ 原生Linux全量矩阵（5 mode × 4 ctx × 3 gpu_util = 60 config，已解除阻塞）
- ⬜ 系统开销报告
- ⬜ 比赛PPT + 演示视频

### 网络限制关键修复（2026-06-29）

- `saver_workload.py:_tokens_for_text()` 的 `AutoTokenizer.from_pretrained` 在AutoDL（中国境内，huggingface.co 被墙）上无限阻塞。修复：`local_files_only=True` + 5s超时 + fallback到本地tokenizer。
- WSL2 通过代理访问国外网站 → 不受 GFW 影响。本赛题 GitLab (`gitlab.eduxiji.net`) 为国内平台，可直连。
- 网络策略：已知被墙网站（huggingface.co）用镜像/本地文件；其他国外网站先试后超时，不直接放弃。
- 教训：benchmark客户端进程和vLLM服务器子进程的环境变量不同。服务器有 `HF_ENDPOINT=https://hf-mirror.com`（国内镜像）≠客户端有。

## 不做

- 不修改vLLM源码
- 不把LMCache策略插件收益写成SAVER收益
- 不用TTFT比（统计幻觉）
