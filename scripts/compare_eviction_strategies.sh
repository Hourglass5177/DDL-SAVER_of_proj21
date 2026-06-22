#!/usr/bin/env bash
# Aggregate eviction strategy smoke test results into a comparison table.
#
# Usage:
#   ./scripts/compare_eviction_strategies.sh [results_dir] [glob_pattern]
#
# Default: reads experiments/results/eviction_smoke_*.jsonl
set -euo pipefail

RESULTS_DIR="${1:-experiments/results}"
GLOB="${2:-eviction_smoke_*.jsonl}"

cd "$(dirname "$0")/.."

echo "# Eviction Strategy Smoke Test Comparison"
echo ""
echo "| Strategy | Speedup | Verdict | Cached Tokens | Load (s) |"
echo "|----------|---------|---------|---------------|----------|"

for f in $RESULTS_DIR/$GLOB; do
    if [ -f "$f" ]; then
        while IFS= read -r line; do
            strategy=$(echo "$line" | python -c "import sys,json; d=json.load(sys.stdin); print(d.get('strategy','?'))" 2>/dev/null)
            speedup=$(echo "$line" | python -c "import sys,json; d=json.load(sys.stdin); print(d.get('speedup','-'))" 2>/dev/null)
            verdict=$(echo "$line" | python -c "import sys,json; d=json.load(sys.stdin); print(d.get('verdict','?'))" 2>/dev/null)
            cached=$(echo "$line" | python -c "import sys,json; d=json.load(sys.stdin); s=d.get('second',{}); print(s.get('num_cached_tokens','-'))" 2>/dev/null)
            load=$(echo "$line" | python -c "import sys,json; d=json.load(sys.stdin); print(d.get('load_seconds','-'))" 2>/dev/null)
            echo "| $strategy | $speedup | $verdict | $cached | $load |"
        done < "$f"
    fi
done

echo ""
echo "Generated: $(date)"
