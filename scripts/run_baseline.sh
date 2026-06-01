#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

exec "${SCRIPT_DIR}/run_simulator.sh" \
  --gpu-blocks 4 \
  --cpu-blocks 8 \
  --storage-blocks 16 \
  --steps 32 \
  --working-set 12
