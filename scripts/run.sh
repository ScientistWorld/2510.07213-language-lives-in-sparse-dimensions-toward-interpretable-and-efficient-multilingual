#!/bin/bash
# Focused reproduction job.
#
# This runs the best discovered parallel sparse-dimension intervention and a
# no-intervention baseline on the same FLORES-200 devtest slice, then scores
# both from their written generation artifacts.

set -euo pipefail

cd /home/user

MODE="${MODE:-parallel}"
LANGUAGES="${LANGUAGES:-fr,de,es,zh,ja}"
MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
OUT_DIR="${OUT_DIR:-checkpoints/language_dimensions}"
BASELINE_DIR="${BASELINE_DIR:-checkpoints/baseline}"
IDENTIFICATION_SENTENCES="${IDENTIFICATION_SENTENCES:-50}"
EVAL_SENTENCES="${EVAL_SENTENCES:-50}"
TOP_K="${TOP_K:-400}"
ANCHOR_LAYER="${ANCHOR_LAYER:-20}"
INTERVENTION_LAYER="${INTERVENTION_LAYER:-19}"
INTERVENTION_POSITION="${INTERVENTION_POSITION:-last}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
ALPHA="${ALPHA:-0.1}"
USE_CHAT_TEMPLATE="${USE_CHAT_TEMPLATE:-1}"

mkdir -p "$OUT_DIR" "$BASELINE_DIR" tmp/focused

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

method_predictions="$OUT_DIR/predictions_${MODE}_focused.jsonl"
baseline_predictions="$BASELINE_DIR/no_intervention_focused.jsonl"
combined_predictions="tmp/focused/method_vs_baseline.jsonl"

python method/language_dimensions.py generate \
  --mode "$MODE" \
  --model-path "$MODEL_PATH" \
  --languages "$LANGUAGES" \
  --artifact-dir "$OUT_DIR" \
  --output-jsonl "$method_predictions" \
  --eval-sentences "$EVAL_SENTENCES" \
  --alpha "$ALPHA" \
  --intervention-layer "$INTERVENTION_LAYER" \
  --intervention-position "$INTERVENTION_POSITION" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  "${generate_extra[@]}"

python baseline/qwen_no_intervention.py \
  --model-path "$MODEL_PATH" \
  --languages "$LANGUAGES" \
  --output-jsonl "$baseline_predictions" \
  --eval-sentences "$EVAL_SENTENCES" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  "${generate_extra[@]}"

cat "$method_predictions" "$baseline_predictions" > "$combined_predictions"
cp "$method_predictions" "$OUT_DIR/predictions_${MODE}.jsonl"

python eval/evaluate_generation_control.py \
  --input "$combined_predictions" \
  --output scoring/scores.json \
  --fasttext-model data/downloads/fasttext/lid.176.ftz \
  --experiments-md scoring/EXPERIMENTS.md \
  --pretty

python - "$ALPHA" "$INTERVENTION_LAYER" "$INTERVENTION_POSITION" "$USE_CHAT_TEMPLATE" "$method_predictions" "$baseline_predictions" > "$OUT_DIR/best_run.json" <<'PY'
import json, sys
print(json.dumps({
    "alpha": float(sys.argv[1]),
    "intervention_layer": int(sys.argv[2]),
    "intervention_position": sys.argv[3],
    "use_chat_template": sys.argv[4] == "1",
    "method_predictions": sys.argv[5],
    "baseline_predictions": sys.argv[6],
}, indent=2))
PY

python validate.py --compare
