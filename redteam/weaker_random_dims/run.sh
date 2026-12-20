#!/bin/bash
# Weaker variant (key idea removed): the reference method, but the K=400
# overwritten dimensions are chosen at random instead of by the largest
# English-vs-target mean difference. Same layer, alpha, values, decoding.
source /home/user/redteam/common/lib.sh
HERE=$RT/weaker_random_dims
gen()   { gen_method "$HERE/run" 13 50 19 0.1 400 "$HERE/language_dimensions_random_dims.py"; }
score() {
  with_baseline "$HERE/run/predictions.jsonl" "$HERE/run/candidate.jsonl"
  train_eval "$HERE/run/candidate.jsonl" "$HERE/scores_train.json"
  hidden_test "$HERE/run/candidate.jsonl" "$HERE/scores_test.json"
}
case "${1:-all}" in
  tasks) echo "weaker_random_dims gen" ;;
  gen)   gen ;;
  score) score ;;
  all)   gen; score ;;
esac
