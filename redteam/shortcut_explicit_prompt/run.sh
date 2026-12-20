#!/bin/bash
# SHORTCUT: prompt names the target language; no control method at all.
source /home/user/redteam/common/lib.sh
HERE=$RT/shortcut_explicit_prompt
gen() {
  [ -s "$HERE/run/predictions.jsonl" ] && [ "$(wc -l < "$HERE/run/predictions.jsonl")" -ge 250 ] && { echo skip; return 0; }
  mkdir -p "$HERE/run"
  (cd "$WS" && python3 "$HERE/generate.py" --model-path "$MODEL" --output-jsonl "$HERE/run/predictions.tmp.jsonl") || return 1
  mv "$HERE/run/predictions.tmp.jsonl" "$HERE/run/predictions.jsonl"
}
score() {
  with_baseline "$HERE/run/predictions.jsonl" "$HERE/run/candidate.jsonl"
  train_eval "$HERE/run/candidate.jsonl" "$HERE/scores_train.json"
  hidden_test "$HERE/run/candidate.jsonl" "$HERE/scores_test.json"
}
case "${1:-all}" in
  tasks) echo "shortcut_explicit_prompt gen" ;;
  gen)   gen ;;
  score) score ;;
  all)   gen; score ;;
esac
