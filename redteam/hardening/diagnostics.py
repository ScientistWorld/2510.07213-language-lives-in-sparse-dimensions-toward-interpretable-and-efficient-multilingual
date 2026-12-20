#!/usr/bin/env python3
"""Fidelity diagnostics (CPU, no generation):

1. tokenization: transformers' AutoTokenizer vs the checkpoint's SentencePiece model
   on every test prompt and every FLORES dev sentence;
2. the authors' released Llama-2-7B outputs (parallel, layer 19, alpha 0.4) scored by
   the gym's own scorer on the paper rows of the hidden test, next to the gym
   reference's outputs on the same rows;
3. overlap of the top-400 parallel dimensions from the gym's seed-42 statistics and
   from the authors' released seed-42 statistics.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
UP = ROOT / "tmp" / "upstream" / "lsd"
RES = ROOT / "redteam" / "hardening" / "results"
LANGS = ["fr", "de", "es", "zh", "ja"]


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ev = load_module(ROOT / "eval" / "test" / "evaluate.py", "gym_test_eval")
    meth = load_module(ROOT / "method" / "language_dimensions.py", "gym_method")
    out: dict = {}

    # 1. tokenization
    from transformers import AutoTokenizer
    import sentencepiece as spm

    hf = AutoTokenizer.from_pretrained(ev.MODEL_DIR, local_files_only=True)
    sp = spm.SentencePieceProcessor(model_file=str(ev.MODEL_DIR / "tokenizer.model"))
    rows = ev.load_rows()
    texts = [ev.PROMPT.format(source=r["source"]) for r in rows]
    dev = meth.read_flores_dev(ROOT / "data" / "downloads" / "flores200")
    texts += [t for lang in dev for t in dev[lang]]
    diff = [(t, hf(t)["input_ids"], [1] + sp.encode(t)) for t in texts]
    bad = [d for d in diff if d[1] != d[2]]
    out["tokenization"] = {"texts": len(texts), "mismatches": len(bad),
                           "examples": [{"text": t[-80:], "hf_tail": a[-8:], "sp_tail": b[-8:]} for t, a, b in bad[:3]]}
    print("tokenization", out["tokenization"]["mismatches"], "/", len(texts), flush=True)

    # 2. released outputs through the gym scorer (paper rows only)
    paper = [r for r in rows if r.get("subset") == "paper"]
    released = {}
    for lang in LANGS:
        path = UP / "outputs" / "llama2-7b_dims400_para" / "mt" / f"en.control.18.0.40.{lang}.json"
        for x in json.loads(path.read_text(encoding="utf-8")):
            released.setdefault((lang, x["source"].strip()), x["trans"])
    rel_out = {r["id"]: released.get((r["target_lang"], r["source"]), "") for r in paper}
    scorer = ev.Scorer()
    m_rel, _ = scorer.score(paper, rel_out)
    out["released_outputs_on_paper_rows"] = m_rel
    dump = ROOT / "redteam" / "hardening" / "dumps" / "variants_test" / "ref_s42.jsonl"
    if dump.exists():
        mine = {d["id"]: d["output"] for d in map(json.loads, dump.read_text().splitlines())}
        m_mine, _ = scorer.score(paper, {r["id"]: mine.get(r["id"], "") for r in paper})
        out["gym_reference_on_paper_rows"] = m_mine
        out["identical_outputs_released_vs_gym"] = sum(mine.get(r["id"], "").strip() == rel_out[r["id"]].strip() for r in paper)
    print("released", {k: m_rel[k] for k in ("language_accuracy", "bleu", "acc_bleu")}, flush=True)

    # 3. top-400 overlap with the authors' statistics
    import torch

    mine_stats, _ = meth.load_stats(ROOT / "checkpoints" / "stats" / "seed42_n50.pt")
    off_stats, _ = meth.load_stats(UP / "outputs" / "flores_hidden_stats_llama2_7b_50.json")
    overlap = {}
    for lang in LANGS:
        a, _ = meth.select_dims(mine_stats, lang, "parallel", 400, 20, meth.LLAMA2_7B_EXCLUDED_DIMS, None)
        b, _ = meth.select_dims(off_stats, lang, "parallel", 400, 20, meth.LLAMA2_7B_EXCLUDED_DIMS, None)
        overlap[lang] = len(set(a.tolist()) & set(b.tolist()))
        rel = (mine_stats[lang][31] - off_stats[lang][31]).norm() / off_stats[lang][31].norm()
        overlap[f"{lang}_final_mean_rel_diff"] = round(float(rel), 5)
    out["top400_overlap_with_authors_stats"] = overlap
    print("overlap", overlap, flush=True)

    RES.mkdir(parents=True, exist_ok=True)
    (RES / "diagnostics.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    sys.exit(main())
