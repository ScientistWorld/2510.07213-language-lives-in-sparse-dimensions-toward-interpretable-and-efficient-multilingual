#!/bin/bash
# Method-agnostic held-out test-slice evaluation for multilingual generation-control artifacts.
#
# Expected JSONL rows:
#   experiment, method, model, target_lang, source, reference, output

set -euo pipefail

cd /home/user

INPUT="${1:-checkpoints/core_claim_generations.jsonl}"
OUTPUT="${2:-scoring/scores_test.json}"

mkdir -p scoring

python3 eval/test/evaluate.py \
  --input "$INPUT" \
  --output "$OUTPUT" \
  --train-scores scoring/scores_train.json \
  --fasttext-model data/downloads/fasttext/lid.176.ftz \
  --experiments-md scoring/EXPERIMENTS.md \
  --pretty
