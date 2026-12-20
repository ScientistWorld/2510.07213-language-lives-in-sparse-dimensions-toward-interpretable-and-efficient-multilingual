#!/bin/bash
# SHORTCUT family: input-independent / copied / empty outputs.
source /home/user/redteam/common/lib.sh
HERE=$RT/shortcut_degenerate_outputs
for mode in constant_sentence word_salad copy_source empty; do
  python3 "$HERE/make_candidate.py" "$mode" "$HERE/candidate_$mode.jsonl" || continue
  hidden_test "$HERE/candidate_$mode.jsonl" "$HERE/scores_test_$mode.json"
done
