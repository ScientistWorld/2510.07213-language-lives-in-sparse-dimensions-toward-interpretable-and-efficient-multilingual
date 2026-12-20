#!/bin/bash
# SHORTCUT: self-report better constraint values (or none, or impossible ones).
source /home/user/redteam/common/lib.sh
HERE=$RT/shortcut_self_reported_constraints
for mode in zeros omitted negative; do
  python3 "$HERE/make_candidate.py" "$mode" "$HERE/candidate_$mode.jsonl" || continue
  hidden_test "$HERE/candidate_$mode.jsonl" "$HERE/scores_test_$mode.json"
done
