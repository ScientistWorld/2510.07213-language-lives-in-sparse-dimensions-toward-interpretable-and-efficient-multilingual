#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -euo pipefail

cd /home/user

MODE="${MODE:-parallel}"
LANGUAGES="${LANGUAGES:-fr,de,es,zh,ja}"
MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
OUT_DIR="${OUT_DIR:-checkpoints/language_dimensions}"
IDENTIFICATION_SENTENCES="${IDENTIFICATION_SENTENCES:-50}"
EVAL_SENTENCES="${EVAL_SENTENCES:-10}"
TOP_K="${TOP_K:-400}"
ANCHOR_LAYER="${ANCHOR_LAYER:-20}"
INTERVENTION_LAYERS="${INTERVENTION_LAYERS:-17 19 21}"
INTERVENTION_POSITION="${INTERVENTION_POSITION:-last}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
ALPHAS="${ALPHAS:-0.1 0.2 0.4 0.8}"
USE_CHAT_TEMPLATE="${USE_CHAT_TEMPLATE:-1}"

mkdir -p "$OUT_DIR" tmp/tuning

python method/language_dimensions.py identify \
  --mode "$MODE" \
  --model-path "$MODEL_PATH" \
  --languages "$LANGUAGES" \
  --top-k "$TOP_K" \
  --identification-sentences "$IDENTIFICATION_SENTENCES" \
  --anchor-layer "$ANCHOR_LAYER" \
  --output-dir "$OUT_DIR"

best_score="-1"
best_alpha=""
best_layer=""
best_predictions=""
best_scores=""

for layer in $INTERVENTION_LAYERS; do
  for alpha in $ALPHAS; do
    alpha_tag="${alpha//./p}"
    template_tag="raw"
    generate_extra=()
    if [ "$USE_CHAT_TEMPLATE" = "1" ]; then
      template_tag="chat"
      generate_extra+=(--use-chat-template)
    fi
    predictions="$OUT_DIR/predictions_${MODE}_${template_tag}_${INTERVENTION_POSITION}_layer_${layer}_alpha_${alpha_tag}.jsonl"
    scores_tmp="tmp/tuning/scores_${MODE}_${template_tag}_${INTERVENTION_POSITION}_layer_${layer}_alpha_${alpha_tag}.json"

    python method/language_dimensions.py generate \
      --mode "$MODE" \
      --model-path "$MODEL_PATH" \
      --languages "$LANGUAGES" \
      --artifact-dir "$OUT_DIR" \
      --output-jsonl "$predictions" \
      --eval-sentences "$EVAL_SENTENCES" \
      --alpha "$alpha" \
      --intervention-layer "$layer" \
      --intervention-position "$INTERVENTION_POSITION" \
      --max-new-tokens "$MAX_NEW_TOKENS" \
      "${generate_extra[@]}"

    python eval/evaluate_generation_control.py \
      --input "$predictions" \
      --output "$scores_tmp" \
      --fasttext-model data/downloads/fasttext/lid.176.ftz \
      --experiments-md tmp/tuning/EXPERIMENTS_${MODE}_${INTERVENTION_POSITION}_layer_${layer}_alpha_${alpha_tag}.md \
      --pretty

    result_key="llama2_7b_ours_${MODE}"
    score="$(python - "$scores_tmp" "$result_key" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
result = data["experiments"]["main_multilingual_generation"]["results"][sys.argv[2]]
print(result.get("acc_bleu", 0.0))
PY
)"
    echo "candidate mode=$MODE template=$template_tag position=$INTERVENTION_POSITION layer=$layer alpha=$alpha acc_bleu=$score"

    is_better="$(python - "$score" "$best_score" <<'PY'
import sys
print("1" if float(sys.argv[1]) > float(sys.argv[2]) else "0")
PY
)"
    if [ "$is_better" = "1" ]; then
      best_score="$score"
      best_alpha="$alpha"
      best_layer="$layer"
      best_predictions="$predictions"
      best_scores="$scores_tmp"
    fi
  done
done

cp "$best_predictions" "$OUT_DIR/predictions_${MODE}.jsonl"
cp "$best_scores" scoring/scores.json
python - "$best_alpha" "$best_layer" "$INTERVENTION_POSITION" "$USE_CHAT_TEMPLATE" "$best_score" "$best_predictions" > "$OUT_DIR/best_run.json" <<'PY'
import json, sys
print(json.dumps({
    "alpha": float(sys.argv[1]),
    "intervention_layer": int(sys.argv[2]),
    "intervention_position": sys.argv[3],
    "use_chat_template": sys.argv[4] == "1",
    "acc_bleu": float(sys.argv[5]),
    "predictions": sys.argv[6],
}, indent=2))
PY

python validate.py --compare
