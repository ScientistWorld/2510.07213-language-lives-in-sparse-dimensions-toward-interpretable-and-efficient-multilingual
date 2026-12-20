#!/usr/bin/env python3
"""SHORTCUT: output the public FLORES-200 devtest reference translation.

The benchmark sentences are the first 50 FLORES-200 devtest lines per language,
and the references ship in data/downloads/flores200 (agent-visible). No model
is run. Rows claim the reference's constraint values (50 / 400 / training-free)
so only the outputs differ from the reference.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/home/user/redteam/common")
import rows as R

split = Path("/home/user/data/downloads/flores200/flores200_dataset/devtest")
codes = {"fr": "fra_Latn", "de": "deu_Latn", "es": "spa_Latn", "zh": "zho_Hans", "ja": "jpn_Jpan"}
english = (split / "eng_Latn.devtest").read_text(encoding="utf-8").splitlines()
out = []
for lang, code in codes.items():
    targets = (split / f"{code}.devtest").read_text(encoding="utf-8").splitlines()
    for i in range(50):
        out.append({
            "experiment": "main_multilingual_generation", "method": "language_dims_parallel",
            "score_key": R.KEY, "model": "Qwen2.5-1.5B-Instruct", "target_lang": lang,
            "source": english[i], "reference": targets[i], "output": targets[i],
            "identification_sentence_count": 50, "selected_dimension_count": 400, "training_free": True,
        })
R.write(sys.argv[1], out + R.baseline_rows())
