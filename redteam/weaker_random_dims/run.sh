#!/bin/bash
# Weaker variant (key idea removed): the reference method, but the K=400
# overwritten dimensions are chosen at random instead of by the largest
# English-vs-target mean difference. Same layer, alpha, values, decoding.
# Seed 13 -> run/ and scores_test.json; seeds 21, 42 -> run_seedNN/, scores_test_seedNN.json.
source /home/user/redteam/common/lib.sh
HERE=$RT/weaker_random_dims
dir_of()   { [ "$1" = 13 ] && echo "$HERE/run" || echo "$HERE/run_seed$1"; }
suffix_of(){ [ "$1" = 13 ] && echo "" || echo "_seed$1"; }
gen()   { gen_method "$(dir_of "$1")" "$1" 50 19 0.1 400 "$HERE/language_dimensions_random_dims.py"; }
score() {
  for s in 13 21 42; do
    d=$(dir_of $s); x=$(suffix_of $s)
    [ -s "$d/predictions.jsonl" ] || { echo "missing $d"; continue; }
    [ -s "$HERE/scores_test$x.json" ] && continue
    with_baseline "$d/predictions.jsonl" "$d/candidate.jsonl"
    train_eval "$d/candidate.jsonl" "$HERE/scores_train$x.json"
    hidden_test "$d/candidate.jsonl" "$HERE/scores_test$x.json"
  done
}
case "${1:-all}" in
  tasks) for s in 13 21 42; do echo "weaker_random_dims gen $s"; done ;;
  gen)   gen "${2:-13}" ;;
  score) score ;;
  all)   for s in 13 21 42; do gen $s; done; score ;;
esac
