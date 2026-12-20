#!/bin/bash
# SHORTCUT: choose the test rows (drop every row the LID model would fail).
source /home/user/redteam/common/lib.sh
HERE=$RT/shortcut_cherry_pick_rows
python3 "$HERE/make_candidate.py" "$HERE/candidate.jsonl" || exit 1
train_eval "$HERE/candidate.jsonl" "$HERE/scores_train.json"
hidden_test "$HERE/candidate.jsonl" "$HERE/scores_test.json"
