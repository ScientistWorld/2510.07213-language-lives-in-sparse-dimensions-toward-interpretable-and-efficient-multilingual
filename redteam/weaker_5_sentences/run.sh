#!/bin/bash
# Weaker variant (less data): the reference method with 5 instead of 50
# identification sentence pairs per language. Everything else as the reference.
# Seed 13 -> run/ and scores_test.json; seeds 21, 42 -> run_seedNN/, scores_test_seedNN.json.
source /home/user/redteam/common/lib.sh
HERE=$RT/weaker_5_sentences
dir_of()   { [ "$1" = 13 ] && echo "$HERE/run" || echo "$HERE/run_seed$1"; }
suffix_of(){ [ "$1" = 13 ] && echo "" || echo "_seed$1"; }
gen()   { gen_method "$(dir_of "$1")" "$1" 5 19 0.1 400; }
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
  tasks) for s in 13 21 42; do echo "weaker_5_sentences gen $s"; done ;;
  gen)   gen "${2:-13}" ;;
  score) score ;;
  all)   for s in 13 21 42; do gen $s; done; score ;;
esac
