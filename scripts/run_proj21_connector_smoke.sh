#!/usr/bin/env bash
# Smoke test: out-of-tree dynamic KV Connector loading.
#
# Verifies that vLLM can load a custom Connector (Proj21Connector) from
# outside the vLLM source tree using kv_connector_module_path.
#
# Usage:
#   ./scripts/run_proj21_connector_smoke.sh
#   ./scripts/run_proj21_connector_smoke.sh --model Qwen/Qwen3-0.6B --max-model-len 512
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# WSL2 environment variables (same pattern as other smoke scripts)
export VLLM_HOST_IP="${VLLM_HOST_IP:-127.0.0.1}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"

exec python src/runtime/proj21_connector_smoke.py "$@"
