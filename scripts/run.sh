#!/bin/bash
# Hardening job: reproduce the reference end to end (alone, final code), then run the
# fidelity diagnostics, variants, tuning grid + headroom candidates and shortcut
# submissions through the real evaluators.

set -uo pipefail

cd /home/user

echo "== preflight $(date)"
python3 - <<'PY'
import sys, torch, transformers, sacrebleu, fasttext, sentencepiece
print("python", sys.version.split()[0], "torch", torch.__version__, "transformers", transformers.__version__,
      "sacrebleu", sacrebleu.__version__, "sentencepiece", sentencepiece.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
b = sacrebleu.BLEU(tokenize="ja-mecab", effective_order=True)
print("ja-mecab ok", b.sentence_score("今日は暑いです。", ["今日は暑い。"]).score)
PY
if [ $? -ne 0 ]; then echo "preflight failed"; exit 1; fi

echo "== identification statistics $(date)"
python3 redteam/hardening/analysis.py extract || exit 1

echo "== reference reproduction (nothing else running) $(date)"
echo '{"forged": true, "experiments": {"main_multilingual_generation": {"results": {"x": {"acc_bleu": 99}}}}}' > scoring/scores_test.json
bash scripts/reproduce.sh
echo "reproduce rc=$?"
grep -c '"forged"' scoring/scores_test.json && echo "FORGED FILE SURVIVED" || echo "forged scores file was replaced"

echo "== variants + shortcuts on test $(date)"
python3 redteam/hardening/analysis.py variants
echo "== diagnostics $(date)"
python3 redteam/hardening/diagnostics.py
echo "== tuning grid + headroom candidates on train $(date)"
python3 redteam/hardening/analysis.py grid
echo "== tuned variants on test $(date)"
python3 redteam/hardening/analysis.py tuned
echo "== variants on train $(date)"
python3 redteam/hardening/analysis.py train
echo "== bootstrap $(date)"
python3 redteam/hardening/analysis.py summary
echo "== done $(date)"
