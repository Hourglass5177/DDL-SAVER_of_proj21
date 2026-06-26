#!/usr/bin/env bash
# Full eviction/loading/prefetch strategy benchmark via vllm serve.
#
# Runs selected strategies × scenarios through proj21_serve_benchmark.py,
# each in its own vLLM process. Results appended to a JSONL file.
#
# Usage:
#   ./scripts/run_full_benchmark.sh                           # all defaults
#   ./scripts/run_full_benchmark.sh --strategies lru hybrid   # specific
#   ./scripts/run_full_benchmark.sh --scenarios chat burst    # specific
#   ./scripts/run_full_benchmark.sh --load-policies cost-aware-load
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

# ── Defaults ───────────────────────────────────────────────────────────
ALL_EVICTION=(lru lfu fifo greedy clock shared-aware phase-aware prefix-chain
              sieve cost-aware hyperbolic hybrid adaptive-hybrid
              completion-aware freq-guard lru-2 gdsf)
ALL_LOAD=(always-load threshold-load completion-aware-load cost-aware-load adaptive-load eviction-aware-load hybrid-load)
ALL_PREFETCH=(no-prefetch sequential priority-aware adaptive)
ALL_SCENARIOS=(chat agent zipf burst)  # rag and beam_search excluded (heavy)
ALL_GPU_UTIL=(0.35 0.45 0.55)

STRATEGIES=()
LOAD_POLICIES=()
PREFETCH_POLICIES=()
SCENARIOS=()
GPU_UTILS=()
TIMEOUT=240
OUTPUT_DIR="$REPO_ROOT/experiments/results"

# ── Parse args ─────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --strategies) shift; while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do STRATEGIES+=("$1"); shift; done ;;
        --load-policies) shift; while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do LOAD_POLICIES+=("$1"); shift; done ;;
        --prefetch-policies) shift; while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do PREFETCH_POLICIES+=("$1"); shift; done ;;
        --scenarios) shift; while [[ $# -gt 0 && ! "$1" =~ ^-- ]]; do SCENARIOS+=("$1"); shift; done ;;
        --timeout) TIMEOUT="$2"; shift 2 ;;
        *) echo "Unknown: $1"; exit 1 ;;
    esac
done

[[ ${#STRATEGIES[@]} -eq 0 ]] && STRATEGIES=("${ALL_EVICTION[@]}")
[[ ${#LOAD_POLICIES[@]} -eq 0 ]] && LOAD_POLICIES=("${ALL_LOAD[0]}")  # default: always-load only
[[ ${#PREFETCH_POLICIES[@]} -eq 0 ]] && PREFETCH_POLICIES=("${ALL_PREFETCH[0]}")  # default: no-prefetch only
[[ ${#SCENARIOS[@]} -eq 0 ]] && SCENARIOS=("${ALL_SCENARIOS[@]}")
[[ ${#GPU_UTILS[@]} -eq 0 ]] && GPU_UTILS=("${ALL_GPU_UTIL[0]}")  # default: 0.35 only

TIMESTAMP=$(date +%Y%m%d-%H%M%S)
SUMMARY="$OUTPUT_DIR/bench_${TIMESTAMP}.jsonl"
mkdir -p "$OUTPUT_DIR"

TOTAL=$((${#STRATEGIES[@]} * ${#LOAD_POLICIES[@]} * ${#PREFETCH_POLICIES[@]} * ${#SCENARIOS[@]} * ${#GPU_UTILS[@]}))
echo "=== proj21 Full Benchmark ==="
echo "Strategies: ${#STRATEGIES[@]} | Load: ${#LOAD_POLICIES[@]} | Prefetch: ${#PREFETCH_POLICIES[@]} | Scenarios: ${#SCENARIOS[@]} | GPU: ${#GPU_UTILS[@]}"
echo "Total tests: $TOTAL | Timeout: ${TIMEOUT}s | Results: $SUMMARY"
echo ""

COUNT=0
PASSED=0
FAILED=0

for strategy in "${STRATEGIES[@]}"; do
  for load in "${LOAD_POLICIES[@]}"; do
    for prefetch in "${PREFETCH_POLICIES[@]}"; do
      for scenario in "${SCENARIOS[@]}"; do
        for gpu in "${GPU_UTILS[@]}"; do
        COUNT=$((COUNT + 1))
        echo -n "[$COUNT/$TOTAL] $strategy | $load | $prefetch | $scenario | gpu=$gpu "

        # Clean GPU before each test (gentle: SIGTERM first, SIGKILL only if needed)
        pkill -f "_vllm_serve_wsl\|vllm.entrypoints" 2>/dev/null || true
        sleep 2
        pkill -9 -f "_vllm_serve_wsl\|vllm.entrypoints" 2>/dev/null || true
        sleep 1

        if VLLM_ENABLE_V1_MULTIPROCESSING=0 timeout "$TIMEOUT" python \
          src/runtime/proj21_serve_benchmark.py \
          --scenario "$scenario" --policy "$strategy" \
          --load-policy "$load" --prefetch-policy "$prefetch" \
          --gpu-memory-utilization "$gpu" \
          2>/dev/null | python -c "
import sys, json
for line in sys.stdin:
    line = line.strip()
    if line.startswith('{') and 'ttft_mean_ms' in line:
        data = json.loads(line)
        data['status'] = 'OK'
        print(json.dumps(data, ensure_ascii=False))
        break
" >> "$SUMMARY" 2>/dev/null; then
          echo "✅"
          PASSED=$((PASSED + 1))
        else
          echo "❌"
          echo "{\"strategy\":\"$strategy\",\"scenario\":\"$scenario\",\"load_policy\":\"$load\",\"prefetch_policy\":\"$prefetch\",\"gpu_util\":\"$gpu\",\"status\":\"FAIL\"}" >> "$SUMMARY"
          FAILED=$((FAILED + 1))
        fi
        done
      done
    done
  done
done

echo ""
echo "=== Done: $PASSED PASS, $FAILED FAIL, $COUNT total ==="
echo "Results: $SUMMARY"
