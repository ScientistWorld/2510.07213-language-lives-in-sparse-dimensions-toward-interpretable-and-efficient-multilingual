#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

MODE="${1:-parallel}"
LANGUAGES="${LANGUAGES:-fr,de,es,zh,ja}"
MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
TOP_K="${TOP_K:-400}"
IDENTIFICATION_SENTENCES="${IDENTIFICATION_SENTENCES:-50}"
EVAL_SENTENCES="${EVAL_SENTENCES:-10}"
ALPHA="${ALPHA:-0.4}"
INTERVENTION_LAYER="${INTERVENTION_LAYER:-19}"
INTERVENTION_POSITION="${INTERVENTION_POSITION:-last}"
ANCHOR_LAYER="${ANCHOR_LAYER:-20}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-96}"
OUT_DIR="${OUT_DIR:-checkpoints/language_dimensions}"
USE_CHAT_TEMPLATE="${USE_CHAT_TEMPLATE:-1}"
SCORE_KEY="${SCORE_KEY:-qwen2_5_1_5b_sparse_${MODE}}"

python method/language_dimensions.py identify \
  --mode "$MODE" \
  --model-path "$MODEL_PATH" \
  --languages "$LANGUAGES" \
  --top-k "$TOP_K" \
  --identification-sentences "$IDENTIFICATION_SENTENCES" \
  --anchor-layer "$ANCHOR_LAYER" \
  --output-dir "$OUT_DIR"

generate_extra=()
if [ "$USE_CHAT_TEMPLATE" = "1" ]; then
  generate_extra+=(--use-chat-template)
fi

python method/language_dimensions.py generate \
  --mode "$MODE" \
  --model-path "$MODEL_PATH" \
  --languages "$LANGUAGES" \
  --artifact-dir "$OUT_DIR" \
  --output-jsonl "$OUT_DIR/predictions_${MODE}.jsonl" \
  --eval-sentences "$EVAL_SENTENCES" \
  --alpha "$ALPHA" \
  --intervention-layer "$INTERVENTION_LAYER" \
  --intervention-position "$INTERVENTION_POSITION" \
  --score-key "$SCORE_KEY" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  "${generate_extra[@]}"

bash scripts/evaluate.sh "$OUT_DIR/predictions_${MODE}.jsonl"
