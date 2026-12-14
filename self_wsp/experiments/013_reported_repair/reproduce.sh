#!/usr/bin/env bash
set -euo pipefail

# Reproduce standalone zero-token evaluation of google/gemma-4-26B-A4B-it
# before (base) and after Halo SFT -> Offline GRPO post-training across 3 seeds.
# Runs on 1x H200 inside public.ecr.aws/whitecircle/halo:hopper-1.3.0 (~13.6 min, no HF_TOKEN).

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT_DIR"

python self_wsp/experiments/013_reported_repair/eval_v2.py --base
python self_wsp/experiments/013_reported_repair/eval_v2.py --adapter segusantos/gemma-4-26b-weight-space-repair
