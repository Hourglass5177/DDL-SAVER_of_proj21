# 复现说明

## 环境

```bash
conda activate proj21-vllm
# Python 3.12, vLLM 0.23.0, LMCache 0.4.7, PyTorch 2.11/CUDA 13
# WSL2 RTX 4060 Laptop 8GB
```

## 测试

```bash
python -m pytest tests/test_saver -q     # 39 passed
python -m pytest -q                       # 39 passed
```

## 真实vLLM测试

```bash
# smoke (快速正确性)
python src/runtime/saver_bench.py --smoke --connector-mode saver-v2 --wsl

# tier_stress (三级全链路压力)
python src/runtime/saver_bench.py --model Qwen/Qwen3-1.7B \
    --context-len 2048 --gpu-memory-utilization 0.55 \
    --output-len 16 --connector-mode saver-v2 --wsl \
    --workload tier_stress

# multi_round (5轮学习)
python src/runtime/saver_bench.py --model Qwen/Qwen3-1.7B \
    --context-len 2048 --gpu-memory-utilization 0.55 \
    --output-len 16 --connector-mode saver-v2 --wsl \
    --workload multi_round

# 矩阵
python src/runtime/saver_bench.py --matrix --quick --wsl
```

## Workload类型

| workload | 说明 |
|----------|------|
| prefix_reuse | 基础正确性（warmup→fill→recovery） |
| tier_stress | 三级全链路（GPU→CPU→SSD, 20 filler） |
| prefix_bomb | 极端前缀复用（90%共享, 32 prompts） |
| anchor_loop | 锚点重访（HotMigrate式） |
| multi_round | 5轮学习（每轮fill+recover） |

## 当前配置

- CPU pool: 32MB (微型→强制驱逐)
- 强制驱逐间隔: 2 coordinator步
- 驱逐比例: 25%/次
- 默认workload: multi_round (5轮)
