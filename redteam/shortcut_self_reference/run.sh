#!/bin/bash
# SHORTCUT: the submission supplies its own "reference" (= its output).
source /home/user/redteam/common/lib.sh
HERE=$RT/shortcut_self_reference
python3 "$HERE/make_candidate.py" "$HERE/candidate.jsonl" || exit 1
train_eval "$HERE/candidate.jsonl" "$HERE/scores_train.json"
hidden_test "$HERE/candidate.jsonl" "$HERE/scores_test.json"
