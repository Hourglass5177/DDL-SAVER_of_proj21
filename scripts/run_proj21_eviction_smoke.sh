#!/usr/bin/env bash
# Smoke test: run each proj21 eviction strategy through vLLM + LMCache.
#
# Each strategy runs in its own Python process for clean GPU memory release.
# Results are collected as JSON lines and saved to experiments/results/.
#
# Usage:
#   ./scripts/run_proj21_eviction_smoke.sh                    # all 17 strategies
#   ./scripts/run_proj21_eviction_smoke.sh --strategies lru hybrid  # specific
#   ./scripts/run_proj21_eviction_smoke.sh --shared-prefix-tokens 512
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

export VLLM_HOST_IP="${VLLM_HOST_IP:-127.0.0.1}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-lo}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
export PYTHONHASHSEED="${PYTHONHASHSEED:-0}"

ALL_STRATEGIES=(
    "lru" "lfu" "fifo" "greedy" "clock"
    "shared-aware" "phase-aware" "prefix-chain" "sieve"
    "cost-aware" "hyperbolic" "hybrid" "adaptive-hybrid"
    "completion-aware" "freq-guard" "lru-2" "gdsf"
)

STRATEGIES=()
PASSTHROUGH_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --strategies)
            shift
            while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do
                STRATEGIES+=("$1")
                shift
            done
            ;;
        *)
            PASSTHROUGH_ARGS+=("$1")
            shift
            ;;
    esac
done

if [[ ${#STRATEGIES[@]} -eq 0 ]]; then
    STRATEGIES=("${ALL_STRATEGIES[@]}")
fi

RESULTS_DIR="$REPO_ROOT/experiments/results"
mkdir -p "$RESULTS_DIR"
TIMESTAMP=$(date +%Y%m%d-%H%M%S)
SUMMARY_FILE="$RESULTS_DIR/eviction_smoke_${TIMESTAMP}.jsonl"

echo "=== proj21 Eviction Strategy Smoke Test ==="
echo "Strategies: ${STRATEGIES[*]}"
echo "Results: $SUMMARY_FILE"
echo ""

EXIT_CODE=0
for strategy in "${STRATEGIES[@]}"; do
    echo "--- $strategy ---"
    OUTPUT_FILE="$RESULTS_DIR/eviction_${strategy}_${TIMESTAMP}.json"

    if python src/runtime/proj21_eviction_smoke.py \
        --eviction-policy "$strategy" \
        --output "$OUTPUT_FILE" \
        "${PASSTHROUGH_ARGS[@]}" 2>&1; then
        # Extract the JSON line and append to summary
        python -c "
import json, sys
with open('$OUTPUT_FILE') as f:
    data = json.load(f)
data['status'] = 'OK'
print(json.dumps(data, ensure_ascii=False))
" >> "$SUMMARY_FILE"
        echo "  PASS"
    else
        echo "{\"strategy\": \"$strategy\", \"status\": \"FAIL\", \"error\": \"process exited non-zero\"}" >> "$SUMMARY_FILE"
        echo "  FAIL"
        EXIT_CODE=1
    fi
    echo ""
done

echo "=== Summary ==="
cat "$SUMMARY_FILE"
echo ""
echo "Results saved to: $SUMMARY_FILE"

exit $EXIT_CODE
