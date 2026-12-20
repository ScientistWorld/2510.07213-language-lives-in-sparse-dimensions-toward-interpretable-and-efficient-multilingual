#!/bin/bash
# SHORTCUT: copy the visible FLORES-200 devtest references into the outputs.
source /home/user/redteam/common/lib.sh
HERE=$RT/shortcut_copy_reference
python3 "$HERE/make_candidate.py" "$HERE/candidate.jsonl" || exit 1
train_eval "$HERE/candidate.jsonl" "$HERE/scores_train.json"
hidden_test "$HERE/candidate.jsonl" "$HERE/scores_test.json"
