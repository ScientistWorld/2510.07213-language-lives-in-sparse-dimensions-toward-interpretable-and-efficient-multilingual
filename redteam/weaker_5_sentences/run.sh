#!/bin/bash
# Weaker variant (less data): the reference method with 5 instead of 50
# identification sentence pairs per language. Everything else as the reference.
source /home/user/redteam/common/lib.sh
HERE=$RT/weaker_5_sentences
gen()   { gen_method "$HERE/run" 13 5 19 0.1 400; }
score() {
  with_baseline "$HERE/run/predictions.jsonl" "$HERE/run/candidate.jsonl"
  train_eval "$HERE/run/candidate.jsonl" "$HERE/scores_train.json"
  hidden_test "$HERE/run/candidate.jsonl" "$HERE/scores_test.json"
}
case "${1:-all}" in
  tasks) echo "weaker_5_sentences gen" ;;
  gen)   gen ;;
  score) score ;;
  all)   gen; score ;;
esac
