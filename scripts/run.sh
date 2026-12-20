#!/bin/bash
# CPU validation for the packaged multilingual generation-control gym.
# This evaluates the frozen final generation artifact through the standalone
# evaluator and split evaluators, then runs repository validation.

set -euo pipefail

cd /home/user

test -f checkpoints/core_claim_generations.jsonl
test -f data/downloads/fasttext/lid.176.ftz

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh checkpoints/core_claim_generations.jsonl scoring/scores_train.json
bash scripts/evaluate_test.sh checkpoints/core_claim_generations.jsonl scoring/scores_test.json
python validate.py --compare
