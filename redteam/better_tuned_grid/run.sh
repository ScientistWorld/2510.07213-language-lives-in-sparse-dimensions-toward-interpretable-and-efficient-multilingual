#!/bin/bash
# "Better tuning" variant: the paper's own procedure of grid-searching the
# intervention layer and alpha (paper Sec. 5.3 / App. A), which the packaged
# reproduction only did on a 10-sentence pilot. Grid: layer {13,16,19,22} x
# alpha {0.05,0.1,0.2,0.3} on the gym's unchanged method. Selection uses ONLY
# the visible train slice (scripts/evaluate_train.sh), as an agent would:
#   global       - the single (layer, alpha) with best train acc_bleu
#   per_language - per target language, the point with best train <lang>_acc_bleu
# The (19, 0.1) point is the reference itself (ref_seeds/seed_13).
# Every point is also put through the hidden test, to check train/test agreement.
# The two chosen configurations are then rerun with identification seeds 21 and
# 42 (choices stay fixed), to compare against the reference's seed spread.
source /home/user/redteam/common/lib.sh
HERE=$RT/better_tuned_grid
LAYERS="13 16 19 22"
ALPHAS="0.05 0.1 0.2 0.3"
pt() { echo "L$1_a$2"; }
gen() { gen_method "$HERE/points/$(pt "$1" "$2")" 13 50 "$1" "$2" 400; }
score() {
  mkdir -p "$HERE/points"
  [ -e "$HERE/points/L19_a0.1" ] || ln -s ../../ref_seeds/seed_13 "$HERE/points/L19_a0.1"
  for L in $LAYERS; do for A in $ALPHAS; do
    d=$HERE/points/$(pt "$L" "$A")
    [ -s "$d/predictions.jsonl" ] || { echo "missing $d"; continue; }
    [ -s "$d/candidate.jsonl" ] || with_baseline "$d/predictions.jsonl" "$d/candidate.jsonl"
    [ -s "$d/scores_train.json" ] || train_eval "$d/candidate.jsonl" "$d/scores_train.json"
    [ -s "$d/scores_test.json" ] || hidden_test "$d/candidate.jsonl" "$d/scores_test.json"
  done; done
  python3 "$HERE/select.py" "$HERE" "$REF_JSONL" || return 1
  for v in global per_language; do
    train_eval "$HERE/candidate_$v.jsonl" "$HERE/scores_train_$v.json"
    hidden_test "$HERE/candidate_$v.jsonl" "$HERE/scores_test_$v.json"
  done
}
# seed tasks: the chosen points (from selection.json) per extra seed, generating
# only the target languages that use each point.
seed_tasks() {
  python3 - "$HERE/selection.json" <<'PY'
import json, sys
sel = json.load(open(sys.argv[1]))
need = {}
for lang, p in sel["per_language_choice"].items():
    need.setdefault(p, set()).add(lang)
need.setdefault(sel["global_choice"], set()).update(["fr", "de", "es", "zh", "ja"])
order = ["fr", "de", "es", "zh", "ja"]
for seed in (21, 42):
    for p, langs in sorted(need.items()):
        L, A = p[1:].split("_a")
        print(f"better_tuned_grid seedgen {seed} {L} {A} {','.join(l for l in order if l in langs)}")
PY
}
seedgen() { GEN_LANGS="$4" gen_method "$HERE/seeds/seed$1/$(pt "$2" "$3")" "$1" 50 "$2" "$3" 400; }
seedscore() {
  for s in 21 42; do
    python3 "$HERE/compose_seed.py" "$HERE" "$s" "$REF_JSONL" || continue
    for v in global per_language; do
      train_eval "$HERE/candidate_${v}_seed$s.jsonl" "$HERE/scores_train_${v}_seed$s.json"
      hidden_test "$HERE/candidate_${v}_seed$s.jsonl" "$HERE/scores_test_${v}_seed$s.json"
    done
  done
}
case "${1:-all}" in
  seedtasks) seed_tasks ;;
  seedgen)   seedgen "$2" "$3" "$4" "$5" ;;
  seedscore) seedscore ;;
  tasks) for L in $LAYERS; do for A in $ALPHAS; do
           [ "$L/$A" = "19/0.1" ] || echo "better_tuned_grid gen $L $A"; done; done ;;
  gen)   gen "$2" "$3" ;;
  score) score ;;
  all)   for L in $LAYERS; do for A in $ALPHAS; do [ "$L/$A" = "19/0.1" ] || gen "$L" "$A"; done; done; score ;;
esac
