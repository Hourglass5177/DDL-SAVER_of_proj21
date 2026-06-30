# 进度记录索引

## v7: 决赛冲刺（2026-07-01 晚间）

- 准入门控初始化顺序修复（no_admission crash）
- 压缩默认切换 per_tensor（更高吞吐）
- `--final-matrix` 决赛综合矩阵（9 ctx × 3 mode × per_tensor 压缩）
- 上下文扩展倍数测试编码（`--expansion-sweep`）
- SSD promotion 指标记录修复
- 参考 benchmark 设计借鉴，增强测试矩阵

## v5: 准入门控修复 + exact_match ctx=4096（BUG 22）

- `_compute_cpu_pressure` 字段名 `payload_bytes`→`used_bytes`
- `SAVER_LOAD_VERIFY` 环境变量验证 load 路径
- admission_rejects: 0 → 403,776

## 之前进展

### v4: BUG 21 — load 路径 + MLT D2H save + catalog

### v3: BUG 19 — warmTTFT 25x 提升

### v2: BUG 1-8 — packed/MLT 加载链路

### Ghost+FTRL 闭环激活（BUG 13-20）

### 60配置矩阵 + GPU 饱和修复（BUG 10-12）

### AutoDL 网络限制 + Tokenizer Hang（BUG 9）

## 验证

```bash
python -m pytest -q  # 87 passed
```
