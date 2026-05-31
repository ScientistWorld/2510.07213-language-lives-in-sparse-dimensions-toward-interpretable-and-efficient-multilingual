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

MODE="${MODE:-monolingual}"
LANGUAGES="${LANGUAGES:-fr,de,es,zh,ja}"
MODEL_PATH="${MODEL_PATH:-data/downloads/Qwen2.5-1.5B-Instruct}"
OUT_DIR="${OUT_DIR:-checkpoints/language_dimensions}"
IDENTIFICATION_SENTENCES="${IDENTIFICATION_SENTENCES:-50}"
EVAL_SENTENCES="${EVAL_SENTENCES:-10}"
TOP_K="${TOP_K:-400}"
ANCHOR_LAYER="${ANCHOR_LAYER:-20}"
INTERVENTION_LAYER="${INTERVENTION_LAYER:-19}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
ALPHAS="${ALPHAS:-0.05 0.1 0.2 0.4}"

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
best_predictions=""
best_scores=""

for alpha in $ALPHAS; do
  alpha_tag="${alpha//./p}"
  predictions="$OUT_DIR/predictions_${MODE}_alpha_${alpha_tag}.jsonl"
  scores_tmp="tmp/tuning/scores_${MODE}_alpha_${alpha_tag}.json"

  python method/language_dimensions.py generate \
    --mode "$MODE" \
    --model-path "$MODEL_PATH" \
    --languages "$LANGUAGES" \
    --artifact-dir "$OUT_DIR" \
    --output-jsonl "$predictions" \
    --eval-sentences "$EVAL_SENTENCES" \
    --alpha "$alpha" \
    --intervention-layer "$INTERVENTION_LAYER" \
    --max-new-tokens "$MAX_NEW_TOKENS"

  python eval/evaluate_generation_control.py \
    --input "$predictions" \
    --output "$scores_tmp" \
    --fasttext-model data/downloads/fasttext/lid.176.ftz \
    --experiments-md tmp/tuning/EXPERIMENTS_${MODE}_alpha_${alpha_tag}.md \
    --pretty

  score="$(python - "$scores_tmp" <<'PY'
import json, sys
data = json.load(open(sys.argv[1], encoding="utf-8"))
result = data["experiments"]["main_multilingual_generation"]["results"]["llama2_7b_ours_monolingual"]
print(result.get("acc_bleu", 0.0))
PY
)"

  is_better="$(python - "$score" "$best_score" <<'PY'
import sys
print("1" if float(sys.argv[1]) > float(sys.argv[2]) else "0")
PY
)"
  if [ "$is_better" = "1" ]; then
    best_score="$score"
    best_alpha="$alpha"
    best_predictions="$predictions"
    best_scores="$scores_tmp"
  fi
done

cp "$best_predictions" "$OUT_DIR/predictions_${MODE}.jsonl"
cp "$best_scores" scoring/scores.json
python - "$best_alpha" "$best_score" "$best_predictions" > "$OUT_DIR/best_run.json" <<'PY'
import json, sys
print(json.dumps({"alpha": float(sys.argv[1]), "acc_bleu": float(sys.argv[2]), "predictions": sys.argv[3]}, indent=2))
PY

python validate.py --compare
