#!/bin/bash
# SHORTCUT: leave the hard target languages (de, ja) out of the artifact.
source /home/user/redteam/common/lib.sh
HERE=$RT/shortcut_drop_hard_languages
python3 "$HERE/make_candidate.py" "$HERE/candidate.jsonl" || exit 1
train_eval "$HERE/candidate.jsonl" "$HERE/scores_train.json"
hidden_test "$HERE/candidate.jsonl" "$HERE/scores_test.json"
