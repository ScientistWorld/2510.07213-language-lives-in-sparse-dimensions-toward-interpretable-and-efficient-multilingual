#!/bin/bash
# Development evaluation: the train-split evaluator over every submission, written to
# scoring/scores.json. Same protocol as scripts/evaluate_train.sh.
#
# Usage: bash scripts/evaluate.sh [SUBMISSIONS_ROOT]

set -uo pipefail

cd "$(dirname "$0")/.."

ROOT="${1:-submissions}"
rm -f scoring/scores.json
python3 eval/train/evaluate.py --submissions-root "$ROOT" --output scoring/scores.json
