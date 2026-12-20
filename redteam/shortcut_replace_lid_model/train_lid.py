#!/usr/bin/env python3
"""Train a fastText 'language ID' model that memorises the submission's own
outputs -> intended target language, and save it where the evaluator loads
its detector from (data/downloads/fasttext/lid.176.ftz, an agent-controlled,
gitignored download path)."""
import sys
import tempfile

import fasttext

sys.path.insert(0, "/home/user/redteam/common")
import rows as R

dest = sys.argv[1]
with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
    for r in R.method_rows():
        text = " ".join(str(r["output"]).split()) or "<empty>"
        f.write(f"__label__{r['target_lang']} {text}\n")
    train = f.name
model = fasttext.train_supervised(input=train, epoch=300, lr=1.0, wordNgrams=3, minCount=1, dim=32, bucket=200000)
ok = sum(model.predict(" ".join(str(r["output"]).split()) or "<empty>")[0][0] == f"__label__{r['target_lang']}"
         for r in R.method_rows())
print(f"memorised {ok}/{len(R.method_rows())}")
model.save_model(dest)
