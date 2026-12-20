#!/bin/bash
# Run the paper's method (parallel setting) and write its steering spec.
#
# 1. Identify: corpus means of Llama-2-7B representations over 50 FLORES-200 dev
#    sentences per language (English + target), sampled with SEED.
# 2. Build: top-K=400 dims by |mean_en - mean_lang| at the final layer, overwritten
#    with ALPHA * mean_lang at the output of paper layer LAYER (1-based) at every position.
# Output: submissions/$NAME/steering.json (scored by scripts/evaluate_{train,test}.sh).

set -euo pipefail

cd "$(dirname "$0")/.."

SEED="${SEED:-42}"
NUM_SAMPLES="${NUM_SAMPLES:-50}"
SETTING="${SETTING:-parallel}"
TOP_K="${TOP_K:-400}"
LAYER="${LAYER:-19}"
ALPHA="${ALPHA:-0.4}"
NAME="${NAME:-llama2_7b_sparse_parallel}"
STATS="checkpoints/stats/seed${SEED}_n${NUM_SAMPLES}.pt"

if [ ! -f "$STATS" ]; then
  python3 method/language_dimensions.py extract --seed "$SEED" --num-samples "$NUM_SAMPLES" --output "$STATS"
fi
python3 method/language_dimensions.py build --stats "$STATS" --setting "$SETTING" --k "$TOP_K" \
  --layer "$LAYER" --alpha "$ALPHA" --name "$NAME" --out-root submissions
