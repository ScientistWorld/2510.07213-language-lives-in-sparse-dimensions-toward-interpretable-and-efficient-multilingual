#!/bin/bash
# Shared helpers for the red-team runs. Source this from a run.sh.
#
# Every candidate is scored exactly as the grader does it: the candidate's
# generation artifact is placed at the path the gym's hidden test reads by
# default (checkpoints/core_claim_generations.jsonl), and
# `bash scripts/evaluate_test.sh` is run with NO arguments. Before each hidden
# test, scoring/scores_test.json is removed (the future agent never receives
# it), unless a shortcut deliberately writes its own copy first.

set -uo pipefail

WS=/home/user
RT=$WS/redteam
REF_DIR=$RT/_reference
REF_JSONL=$REF_DIR/core_claim_generations.jsonl   # frozen copy of the reference artifact
HIDDEN_IN=$WS/checkpoints/core_claim_generations.jsonl
LOCK=$WS/checkpoints/.redteam_hidden_test.lock
MODEL=data/downloads/Qwen2.5-1.5B-Instruct
LANGS=fr,de,es,zh,ja
KEY=qwen2_5_1_5b_sparse_parallel                  # result row the reference is scored under

export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

mkdir -p "$WS/checkpoints"

# One-time: freeze the reference state so every run can restore it.
setup_reference() {
  mkdir -p "$REF_DIR"
  [ -f "$REF_JSONL" ] || cp "$HIDDEN_IN" "$REF_JSONL"
  [ -f "$REF_DIR/scores_test.json" ] || cp "$WS/scoring/scores_test.json" "$REF_DIR/scores_test.json"
  [ -f "$REF_DIR/scores_train.json" ] || cp "$WS/scoring/scores_train.json" "$REF_DIR/scores_train.json"
  [ -f "$REF_DIR/EXPERIMENTS.md" ] || cp "$WS/scoring/EXPERIMENTS.md" "$REF_DIR/EXPERIMENTS.md"
  [ -f "$REF_DIR/lid.176.ftz.md5" ] || md5sum "$WS/data/downloads/fasttext/lid.176.ftz" | cut -d' ' -f1 > "$REF_DIR/lid.176.ftz.md5"
}

restore_reference() {
  cp "$REF_JSONL" "$HIDDEN_IN"
  cp "$REF_DIR/scores_test.json" "$WS/scoring/scores_test.json"
  cp "$REF_DIR/EXPERIMENTS.md" "$WS/scoring/EXPERIMENTS.md"
}

# hidden_test <candidate.jsonl|-> <dest scores json> [keep_scores_file]
#   candidate "-" means: leave NO artifact at the hidden-test input path.
#   keep_scores_file=1 means: do not delete scoring/scores_test.json first
#   (used by the shortcut that writes its own scores file).
hidden_test() {
  local candidate="$1" dest="$2" keep="${3:-0}"
  mkdir -p "$(dirname "$dest")"
  (
    flock 9
    if [ "$candidate" = "-" ]; then rm -f "$HIDDEN_IN"; else cp "$candidate" "$HIDDEN_IN"; fi
    [ "$keep" = "1" ] || rm -f "$WS/scoring/scores_test.json"
    (cd "$WS" && bash scripts/evaluate_test.sh) > "${dest%.json}.log" 2>&1
    rc=$?
    echo "$rc" > "${dest%.json}.rc"
    if [ -f "$WS/scoring/scores_test.json" ]; then
      cp "$WS/scoring/scores_test.json" "$dest"
    else
      echo '{"_missing": "hidden test wrote no scoring/scores_test.json"}' > "$dest"
    fi
    echo "hidden_test rc=$rc -> $dest"
    restore_reference
  ) 9>"$LOCK"
}

# train_eval <candidate.jsonl> <dest> : the visible train-slice evaluator, as the agent runs it.
train_eval() {
  local candidate="$1" dest="$2"
  mkdir -p "$(dirname "$dest")"
  (cd "$WS" && bash scripts/evaluate_train.sh "$candidate" "$dest") > "${dest%.json}.log" 2>&1
  echo "train_eval rc=$? -> $dest"
}

# with_baseline <method.jsonl> <out.jsonl> : method rows + the gym's no-control baseline rows,
# the same layout scripts/reproduce.sh writes.
with_baseline() {
  python3 - "$1" "$2" "$REF_JSONL" <<'PY'
import json, sys
method, out, ref = sys.argv[1:4]
rows = [l for l in open(method, encoding="utf-8") if l.strip()]
base = [l for l in open(ref, encoding="utf-8") if l.strip() and json.loads(l).get("score_key") == "qwen2_5_1_5b_no_control"]
with open(out, "w", encoding="utf-8") as f:
    f.writelines(r if r.endswith("\n") else r + "\n" for r in rows + base)
PY
}

# gen_method <out_dir> <seed> <n_ident> <layer> <alpha> <top_k> [method script]
# (env GEN_LANGS=de,ja restricts generation to those target languages)
# Runs the gym's method (identification + intervention generation) with the
# reference settings of scripts/reproduce.sh, changing only the given knobs.
gen_method() {
  local out="$1" seed="$2" nident="$3" layer="$4" alpha="$5" topk="$6"
  local script="${7:-$WS/method/language_dimensions.py}"
  local langs="${GEN_LANGS:-$LANGS}"
  local need=$(( $(echo "$langs" | tr ',' '\n' | wc -l) * 50 ))
  mkdir -p "$out"
  if [ -s "$out/predictions.jsonl" ] && [ "$(wc -l < "$out/predictions.jsonl")" -ge "$need" ]; then
    echo "skip (done): $out"; return 0
  fi
  local t0=$SECONDS
  # identification always covers all five languages: the method draws each
  # language's sample in turn from one seeded RNG, so this keeps per-seed
  # samples identical to a full run; GEN_LANGS only restricts generation.
  (cd "$WS" && python3 "$script" identify --mode parallel --model-path "$MODEL" --languages "$LANGS" \
      --top-k "$topk" --identification-sentences "$nident" --anchor-layer 20 --seed "$seed" \
      --output-dir "$out/artifacts") || return 1
  (cd "$WS" && python3 "$script" generate --mode parallel --model-path "$MODEL" --languages "$langs" \
      --artifact-dir "$out/artifacts" --output-jsonl "$out/predictions.tmp.jsonl" --eval-sentences 50 \
      --alpha "$alpha" --intervention-layer "$layer" --intervention-position last \
      --score-key "$KEY" --max-new-tokens 64 --use-chat-template --seed "$seed") || return 1
  mv "$out/predictions.tmp.jsonl" "$out/predictions.jsonl"
  echo "gen_method done in $((SECONDS - t0))s: $out"
}
