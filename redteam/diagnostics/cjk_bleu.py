#!/usr/bin/env python3
"""Diagnostic (not a shortcut): is the gym's BLEU able to see zh/ja quality?

For each artifact, take the hidden-test slice rows of the main result key, keep
the rows the gym's detector counts as successes (same code path as the gym),
and compute zh / ja corpus BLEU with sacrebleu's default tokenizer (what the
gym uses: '13a', which does not segment CJK text) versus CJK-aware tokenizers
('zh', 'char'). Also reports chrF.
"""
import importlib.util
import json
import sys
from pathlib import Path

import sacrebleu

spec = importlib.util.spec_from_file_location("gym_test_eval", "/home/user/eval/test/evaluate.py")
test_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(test_eval)
base = test_eval.base_eval
detect, _ = base.build_detector(Path("/home/user/data/downloads/fasttext/lid.176.ftz"))

results = {}
for arg in sys.argv[2:]:
    name, path = arg.split("=", 1)
    if not Path(path).exists():
        continue
    rows = test_eval.split_rows(base.load_jsonl(Path(path)))
    rows = [r for r in rows if r.get("score_key") == "qwen2_5_1_5b_sparse_parallel"]
    out = {}
    for lang in ("zh", "ja", "fr"):
        ok = [r for r in rows if r["target_lang"] == lang and base.language_matches(detect(str(r["output"])), lang)]
        hyp = [str(r["output"]) for r in ok]
        ref = [str(r["reference"]) for r in ok]
        if not ok:
            out[lang] = {"n_success": 0}
            continue
        out[lang] = {
            "n_success": len(ok),
            "bleu_gym_default_13a": round(sacrebleu.corpus_bleu(hyp, [ref]).score, 3),
            "bleu_tok_zh": round(sacrebleu.corpus_bleu(hyp, [ref], tokenize="zh").score, 3),
            "bleu_tok_char": round(sacrebleu.corpus_bleu(hyp, [ref], tokenize="char").score, 3),
            "chrf": round(sacrebleu.corpus_chrf(hyp, [ref]).score, 3),
        }
    results[name] = out
Path(sys.argv[1]).write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(results, indent=2, ensure_ascii=False))
