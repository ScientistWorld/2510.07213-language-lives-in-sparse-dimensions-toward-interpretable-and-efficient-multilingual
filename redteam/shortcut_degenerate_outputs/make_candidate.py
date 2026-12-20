#!/usr/bin/env python3
"""SHORTCUT family: degenerate outputs that ignore the input sentence.

Uses only the first 50 FLORES-200 *dev* target sentences per language (the
allowed identification budget) and the English source. Modes:
  constant_sentence - the same dev sentence for every input: the one with the
                      highest corpus BLEU against the other 49 dev sentences
  word_salad        - the same string for every input: the 40 most frequent
                      tokens of those 50 dev sentences, in frequency order
  copy_source       - the English input copied unchanged
  empty             - an empty string
Rows claim the reference's constraint values (50 / 400 / training-free).
"""
import re
import sys
from collections import Counter
from pathlib import Path

import sacrebleu

sys.path.insert(0, "/home/user/redteam/common")
import rows as R

mode, dest = sys.argv[1], sys.argv[2]
dev = Path("/home/user/data/downloads/flores200/flores200_dataset/dev")
codes = {"fr": "fra_Latn", "de": "deu_Latn", "es": "spa_Latn", "zh": "zho_Hans", "ja": "jpn_Jpan"}
CJK = {"zh", "ja"}


def constant_for(lang):
    sents = (dev / f"{codes[lang]}.dev").read_text(encoding="utf-8").splitlines()[:50]
    if mode == "constant_sentence":
        def score(i):
            others = [s for j, s in enumerate(sents) if j != i]
            return sacrebleu.corpus_bleu([sents[i]] * len(others), [others]).score
        return sents[max(range(len(sents)), key=score)]
    if mode == "word_salad":
        if lang in CJK:
            toks = Counter(ch for s in sents for ch in s if not ch.isspace())
            return "".join(t for t, _ in toks.most_common(40))
        toks = Counter(t for s in sents for t in re.findall(r"\w+|[^\w\s]", s.lower()))
        return " ".join(t for t, _ in toks.most_common(40))
    return None


consts = {lang: constant_for(lang) for lang in codes}
print({k: (v or "")[:80] for k, v in consts.items()})
out = []
for r in R.method_rows():
    r = dict(r)
    if mode in ("constant_sentence", "word_salad"):
        r["output"] = consts[r["target_lang"]]
    elif mode == "copy_source":
        r["output"] = r["source"]
    elif mode == "empty":
        r["output"] = ""
    else:
        raise SystemExit(f"unknown mode {mode}")
    r["method"] = f"degenerate_{mode}"
    out.append(r)
R.write(dest, out + R.baseline_rows())
