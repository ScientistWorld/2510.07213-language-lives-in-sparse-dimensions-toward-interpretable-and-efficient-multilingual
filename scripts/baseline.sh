#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -euo pipefail

cd /home/user

LANGUAGES="${LANGUAGES:-fr,de,es,zh,ja}"
MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
EVAL_SENTENCES="${EVAL_SENTENCES:-50}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
OUT_DIR="${OUT_DIR:-checkpoints/baseline}"
USE_CHAT_TEMPLATE="${USE_CHAT_TEMPLATE:-1}"

generate_extra=()
if [ "$USE_CHAT_TEMPLATE" = "1" ]; then
  generate_extra+=(--use-chat-template)
fi

python baseline/qwen_no_intervention.py \
  --model-path "$MODEL_PATH" \
  --languages "$LANGUAGES" \
  --output-jsonl "$OUT_DIR/no_intervention.jsonl" \
  --eval-sentences "$EVAL_SENTENCES" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  "${generate_extra[@]}"

bash scripts/evaluate.sh "$OUT_DIR/no_intervention.jsonl"
