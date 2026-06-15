#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

exec "${SCRIPT_DIR}/run_simulator.sh" \
  --model qwen2.5-1.5b \
  --gpu-blocks 128 \
  --cpu-blocks 512 \
  --nvme-blocks 2048 \
  --num-requests 32 \
  --prompt-len-min 128 \
  --prompt-len-max 2048 \
  --output-len-min 64 \
  --output-len-max 1024 \
  --eviction lru \
  --placement always-gpu \
  --migration promote-on-access \
  --prefetch sequential \
  --seed 42 \
  --verbose
