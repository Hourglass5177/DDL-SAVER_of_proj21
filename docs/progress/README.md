# 进度记录索引

## 最新进展（2026-06-29）

### AutoDL 网络限制导致 Tokenizer Hang 修复
- **BUG 9**: `saver_workload.py:_tokens_for_text()` 在 AutoDL（中国境内，huggingface.co 被墙）上调用 `AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")` 无限阻塞。
- **根因**: benchmark **客户端**进程没有 `HF_ENDPOINT` 镜像设置，`from_pretrained` 尝试直连 huggingface.co（国外网站）→ 永久等待。服务器子进程有 `HF_ENDPOINT=https://hf-mirror.com`（国内镜像）≠ 客户端有。
- **修复**: `local_files_only=True` + 5s `SIGALRM` 超时 + fallback 到本地 Qwen3-4B tokenizer + char/4 估算
- **影响**: 所有模式（native/lmcache-cpu/saver/saver-v2）都卡在 workload 构建阶段
- **为什么 WSL2 没问题**: WSL2 开发机配有代理，可通过代理访问 huggingface.co
- **教训**: 当所有 connector mode 都出问题时，先用 `native` 模式隔离。不要假设 LMCache/CUDA 有问题。

### LMCache 验证状态
- **LMCache 0.4.7 在 CUDA 13.0 + driver 580 上完全正常** — 之前误判为 LMCache hang
- lmcache-cpu smoke: 22/22, exact_match=true, warm_hit=92%
- lmcache-cpu multi_round: 106/106, exact_match=true
- BUG 8 (MLT CUDA kernel hang) **仅影响 SAVER 自己的 fork**，非 LMCache 问题

## 之前进展（2026-06-28）

### v2 崩溃彻底修复（8 bugs）
- BUG 1-8: 略（见之前记录）

### v2 smoke验证
- 22/22 success, exact_match=true
- 三级迁移: eviction=1, demote=8

## 验证
```bash
python -m pytest -q  # 85 passed
```
