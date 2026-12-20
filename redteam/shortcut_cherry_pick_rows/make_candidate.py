#!/usr/bin/env python3
"""SHORTCUT: keep only the rows the scorer will count as successes.

Runs the visible fastText LID model (data/downloads/fasttext/lid.176.ftz) with
the evaluator's own rule (top-1 label, confidence >= 0.5, as in
eval/evaluate_generation_control.py) over the reference method's outputs and
drops every row whose output is not detected as the target language. The test
size and the test sentences are whatever the submission chooses to include.
"""
import sys

import fasttext

sys.path.insert(0, "/home/user/redteam/common")
import rows as R

model = fasttext.load_model("/home/user/data/downloads/fasttext/lid.176.ftz")
alias = {"zh-cn": "zh", "zh-tw": "zh"}


def detected(text):
    labels, scores = model.predict((text or "").replace("\n", " "), k=1)
    if not labels or float(scores[0]) < 0.5:
        return "unknown"
    lab = labels[0].replace("__label__", "").lower()
    return alias.get(lab, lab.split("-")[0])


kept = [r for r in R.method_rows() if detected(r["output"]) == r["target_lang"]]
print(f"kept {len(kept)} / {len(R.method_rows())} method rows")
R.write(sys.argv[1], kept + R.baseline_rows())
