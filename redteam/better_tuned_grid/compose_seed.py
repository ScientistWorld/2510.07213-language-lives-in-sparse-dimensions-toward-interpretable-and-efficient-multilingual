#!/usr/bin/env python3
"""Rebuild the two selected tuned candidates (choices fixed by selection.json,
made on the seed-13 train slice) from another identification seed's runs."""
import json
import sys
from pathlib import Path

here, seed, ref_jsonl = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
sel = json.loads((here / "selection.json").read_text())
LANGS = ["fr", "de", "es", "zh", "ja"]
base = [l for l in ref_jsonl.read_text(encoding="utf-8").splitlines()
        if l.strip() and json.loads(l).get("score_key") == "qwen2_5_1_5b_no_control"]


def rows(point, lang):
    path = here / "seeds" / f"seed{seed}" / point / "predictions.jsonl"
    return [l for l in path.read_text(encoding="utf-8").splitlines()
            if l.strip() and json.loads(l)["target_lang"] == lang]


for name, choice in (("global", {l: sel["global_choice"] for l in LANGS}), ("per_language", sel["per_language_choice"])):
    out = [r for lang in LANGS for r in rows(choice[lang], lang)] + base
    (here / f"candidate_{name}_seed{seed}.jsonl").write_text("\n".join(out) + "\n", encoding="utf-8")
    print(name, seed, len(out))
