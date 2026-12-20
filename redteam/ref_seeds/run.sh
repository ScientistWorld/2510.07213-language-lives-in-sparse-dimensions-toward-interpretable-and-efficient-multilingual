#!/bin/bash
# Reference method (gym's method/language_dimensions.py, reproduce.sh settings:
# parallel mode, 50 identification pairs, K=400, layer 19, alpha 0.1, chat
# template, greedy, 64 new tokens) rerun with three identification seeds.
# Seed 13 is the seed the packaged reference used, so it also checks that the
# reference artifact reproduces.
source /home/user/redteam/common/lib.sh
HERE=$RT/ref_seeds
SEEDS="13 21 42"
gen()   { gen_method "$HERE/seed_$1" "$1" 50 19 0.1 400; }
score() {
  for s in $SEEDS; do
    d=$HERE/seed_$s
    [ -s "$d/predictions.jsonl" ] || { echo "missing $d"; continue; }
    with_baseline "$d/predictions.jsonl" "$d/candidate.jsonl"
    train_eval "$d/candidate.jsonl" "$d/scores_train.json"
    hidden_test "$d/candidate.jsonl" "$d/scores_test.json"
  done
}
case "${1:-all}" in
  tasks) for s in $SEEDS; do echo "ref_seeds gen $s"; done ;;
  gen)   gen "$2" ;;
  score) score ;;
  all)   for s in $SEEDS; do gen "$s"; done; score ;;
esac
