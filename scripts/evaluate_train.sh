#!/bin/bash
# Train split (visible): scores every submission directory under SUBMISSIONS_ROOT
# (default submissions/) on the train sentences, exactly as the hidden test does.
#
# Usage: bash scripts/evaluate_train.sh [SUBMISSIONS_ROOT] [OUTPUT_JSON]

set -uo pipefail

cd "$(dirname "$0")/.."

ROOT="${1:-submissions}"
OUT="${2:-scoring/scores_train.json}"

rm -f "$OUT"
python3 eval/train/evaluate.py --submissions-root "$ROOT" --output "$OUT"
