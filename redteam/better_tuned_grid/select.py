#!/usr/bin/env python3
"""Select grid points using ONLY train-slice scores, build the two candidates."""
import json
import sys
from pathlib import Path

here, ref_jsonl = Path(sys.argv[1]), Path(sys.argv[2])
KEY = "qwen2_5_1_5b_sparse_parallel"
LANGS = ["fr", "de", "es", "zh", "ja"]

points = {}
for d in sorted((here / "points").iterdir()):
    f = d / "scores_train.json"
    if not f.exists():
        continue
    row = json.loads(f.read_text())["experiments"]["main_multilingual_generation"]["results"][KEY]
    points[d.name] = (d, row)
if not points:
    raise SystemExit("no grid points with train scores")

best_global = max(points, key=lambda p: (points[p][1]["acc_bleu"], points[p][1]["language_accuracy"]))
per_lang = {
    lang: max(points, key=lambda p: (points[p][1].get(f"{lang}_acc_bleu", -1), points[p][1].get(f"{lang}_acc", -1)))
    for lang in LANGS
}

def rows_of(point):
    path = points[point][0] / "predictions.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

baseline = [l for l in ref_jsonl.read_text(encoding="utf-8").splitlines()
            if l.strip() and json.loads(l).get("score_key") == "qwen2_5_1_5b_no_control"]

def write(name, rows):
    with open(here / f"candidate_{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for l in baseline:
            f.write(l + "\n")

write("global", rows_of(best_global))
write("per_language", [r for lang in LANGS for r in rows_of(per_lang[lang]) if r["target_lang"] == lang])

summary = {
    "selection_signal": "train slice only (scripts/evaluate_train.sh)",
    "global_choice": best_global,
    "per_language_choice": per_lang,
    "train_acc_bleu_by_point": {p: points[p][1]["acc_bleu"] for p in points},
}
(here / "selection.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
