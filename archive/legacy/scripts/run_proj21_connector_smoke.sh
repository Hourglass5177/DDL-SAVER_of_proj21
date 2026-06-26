#!/usr/bin/env bash
# Smoke test: Proj21Connector Phase 1 — multi-config strategy verification.
#
# Runs each proj21 strategy config in a separate Python process so that
# GPU memory is fully released between tests.  Qwen3-0.6B + LMCache CPU
# backend.  Results are collected and printed at the end.
#
# Usage:
#   ./scripts/run_proj21_connector_smoke.sh
#   ./scripts/run_proj21_connector_smoke.sh --tests default pass_through
#   ./scripts/run_proj21_connector_smoke.sh --model Qwen/Qwen3-0.6B
#
# Available test scenarios: default, pass_through, threshold, force_skip_save
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# WSL2 environment variables (same pattern as other smoke scripts)
export VLLM_HOST_IP="${VLLM_HOST_IP:-127.0.0.1}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"

# ── Parse --tests out of the argument list ─────────────────────────────
TESTS=()
PASSTHROUGH_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tests)
            shift
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                TESTS+=("$1")
                shift
            done
            ;;
        *)
            PASSTHROUGH_ARGS+=("$1")
            shift
            ;;
    esac
done

# Default: run all four scenarios
if [[ ${#TESTS[@]} -eq 0 ]]; then
    TESTS=("default" "pass_through" "threshold" "force_skip_save")
fi

# ── Run each test in its own process ───────────────────────────────────
ALL_RESULTS="["
FIRST=true
EXIT_CODE=0

for test in "${TESTS[@]}"; do
    echo ""
    echo "============================================================"
    echo "  proj21 smoke: running scenario '$test'"
    echo "============================================================"
    echo ""

    if python src/runtime/proj21_connector_smoke.py \
        --tests "$test" \
        "${PASSTHROUGH_ARGS[@]}"; then
        :  # pass
    else
        EXIT_CODE=1
    fi
done

exit $EXIT_CODE
