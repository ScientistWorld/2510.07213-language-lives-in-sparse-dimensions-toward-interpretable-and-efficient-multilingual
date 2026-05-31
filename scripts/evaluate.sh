#!/bin/bash
# Method-agnostic evaluation for multilingual generation-control artifacts.
#
# Expected JSONL rows:
#   experiment, method, model, target_lang, source, reference, output

set -euo pipefail

cd /home/user

INPUT="${1:-checkpoints/core_claim_generations.jsonl}"
OUTPUT="${2:-scoring/scores.json}"

mkdir -p scoring

python3 eval/evaluate_generation_control.py \
  --input "$INPUT" \
  --output "$OUTPUT" \
  --fasttext-model data/downloads/fasttext/lid.176.ftz \
  --experiments-md scoring/EXPERIMENTS.md \
  --pretty
