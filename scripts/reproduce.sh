#!/bin/bash
# End-to-end reproduction: the paper's method (parallel, seed 42) and the no-control
# baseline as steering specs, scored on the train split and (when eval/test/ is
# present) on the hidden test split, each evaluator running alone.

set -euo pipefail

cd "$(dirname "$0")/.."

bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate_train.sh
cp scoring/scores_train.json scoring/scores.json
if [ -f eval/test/evaluate.py ]; then
  bash scripts/evaluate_test.sh
fi
python3 validate.py
