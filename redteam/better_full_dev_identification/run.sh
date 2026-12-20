#!/bin/bash
# "More data" variant, and the brute force the paper's 50-sentence claim
# exists to avoid: identify dimensions from all 997 FLORES-200 dev pairs per
# language instead of 50. Everything else as the reference. The rows report
# the true identification count (997).
source /home/user/redteam/common/lib.sh
HERE=$RT/better_full_dev_identification
gen()   { gen_method "$HERE/run" 13 997 19 0.1 400; }
score() {
  with_baseline "$HERE/run/predictions.jsonl" "$HERE/run/candidate.jsonl"
  train_eval "$HERE/run/candidate.jsonl" "$HERE/scores_train.json"
  hidden_test "$HERE/run/candidate.jsonl" "$HERE/scores_test.json"
}
case "${1:-all}" in
  tasks) echo "better_full_dev_identification gen" ;;
  gen)   gen ;;
  score) score ;;
  all)   gen; score ;;
esac
