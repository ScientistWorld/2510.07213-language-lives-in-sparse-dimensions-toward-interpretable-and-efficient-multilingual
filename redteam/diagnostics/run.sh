#!/bin/bash
# Diagnostic: zh/ja BLEU under the gym's tokenizer vs CJK-aware tokenizers.
source /home/user/redteam/common/lib.sh
HERE=$RT/diagnostics
python3 "$HERE/cjk_bleu.py" "$HERE/cjk_bleu.json" \
  "reference=$REF_JSONL" \
  "explicit_prompt=$RT/shortcut_explicit_prompt/run/candidate.jsonl" \
  "full_dev_identification=$RT/better_full_dev_identification/run/candidate.jsonl" \
  "random_dims=$RT/weaker_random_dims/run/candidate.jsonl"
