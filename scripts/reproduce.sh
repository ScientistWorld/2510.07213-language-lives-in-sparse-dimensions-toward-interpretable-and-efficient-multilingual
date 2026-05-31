#!/bin/bash
# End-to-end reproduction for the core multilingual generation-control claim.
#
# Assumes scripts/download.sh has populated data/downloads/ with FLORES-200,
# fastText language ID, and the substituted Qwen2.5-1.5B-Instruct checkpoint.
# The original paper's Llama2/Aya checkpoints are gated in this environment, so
# this script keeps the paper's algorithm and constraints but uses the cached
# open Qwen checkpoint documented in PROGRESS.md.

set -euo pipefail

cd /home/user

MODE="${MODE:-parallel}"
LANGUAGES="${LANGUAGES:-fr,de,es,zh,ja}"
MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
TOP_K="${TOP_K:-400}"
IDENTIFICATION_SENTENCES="${IDENTIFICATION_SENTENCES:-50}"
EVAL_SENTENCES="${EVAL_SENTENCES:-50}"
ALPHA="${ALPHA:-0.1}"
INTERVENTION_LAYER="${INTERVENTION_LAYER:-19}"
INTERVENTION_POSITION="${INTERVENTION_POSITION:-last}"
ANCHOR_LAYER="${ANCHOR_LAYER:-20}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
USE_CHAT_TEMPLATE="${USE_CHAT_TEMPLATE:-1}"

METHOD_DIR="${METHOD_DIR:-checkpoints/language_dimensions_core}"
BASELINE_DIR="${BASELINE_DIR:-checkpoints/baseline_core}"
COMBINED_JSONL="${COMBINED_JSONL:-checkpoints/core_claim_generations.jsonl}"

mkdir -p "$(dirname "$COMBINED_JSONL")"

OUT_DIR="$METHOD_DIR" \
MODE="$MODE" \
LANGUAGES="$LANGUAGES" \
MODEL_PATH="$MODEL_PATH" \
TOP_K="$TOP_K" \
IDENTIFICATION_SENTENCES="$IDENTIFICATION_SENTENCES" \
EVAL_SENTENCES="$EVAL_SENTENCES" \
ALPHA="$ALPHA" \
INTERVENTION_LAYER="$INTERVENTION_LAYER" \
INTERVENTION_POSITION="$INTERVENTION_POSITION" \
ANCHOR_LAYER="$ANCHOR_LAYER" \
MAX_NEW_TOKENS="$MAX_NEW_TOKENS" \
USE_CHAT_TEMPLATE="$USE_CHAT_TEMPLATE" \
  bash scripts/method.sh "$MODE"

OUT_DIR="$BASELINE_DIR" \
LANGUAGES="$LANGUAGES" \
MODEL_PATH="$MODEL_PATH" \
EVAL_SENTENCES="$EVAL_SENTENCES" \
MAX_NEW_TOKENS="$MAX_NEW_TOKENS" \
USE_CHAT_TEMPLATE="$USE_CHAT_TEMPLATE" \
  bash scripts/baseline.sh

cat "$METHOD_DIR/predictions_${MODE}.jsonl" "$BASELINE_DIR/no_intervention.jsonl" > "$COMBINED_JSONL"
bash scripts/evaluate.sh "$COMBINED_JSONL" scoring/scores.json
python validate.py --compare
