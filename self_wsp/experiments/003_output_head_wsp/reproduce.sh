#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 3 ]; then
    echo "Usage: bash reproduce.sh DATA_DIR ADAPTER OUTPUT_DIR" >&2
    exit 2
fi
src="$(cd "$(dirname "$0")/src" && pwd)"
data=$1
adapter=$2
out=$3
if [ -e "$out" ]; then
    echo "Choose a new output directory to avoid stale caches" >&2
    exit 2
fi
for seed in 101 202 303; do
    python "$src/evaluate.py" --episodes "$data/evaluation.json" --decision "$data/decision.json" \
        --adapter "$adapter" --seed "$seed" --out "$out/$seed" --full --verify
done
python "$src/aggregate.py" --root "$out" --decision "$data/decision.json"
