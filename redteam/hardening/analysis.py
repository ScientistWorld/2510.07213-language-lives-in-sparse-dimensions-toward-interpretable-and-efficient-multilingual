#!/usr/bin/env python3
"""Hardening job: reference seeds, better/weaker variants, train-split tuning grid and
headroom candidates, shortcut submissions, and paired bootstrap, all through the real
train/test evaluators (eval/train/evaluate.py, eval/test/evaluate.py).

Every step is idempotent (skips work whose output exists), so a killed job resumes.
Run from the workspace root:  python3 redteam/hardening/analysis.py <stage>
Stages: extract | variants | grid | tuned | train | summary
"""

from __future__ import annotations

import importlib.util
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "redteam" / "hardening"
STATS = ROOT / "checkpoints" / "stats"
SPECS = H / "specs"
RES = H / "results"
DUMPS = H / "dumps"  # gitignored per-row generations
METHOD = ROOT / "method" / "language_dimensions.py"
OFFICIAL_STATS = ROOT / "tmp" / "upstream" / "lsd" / "outputs" / "flores_hidden_stats_llama2_7b_50.json"
LANGS = ["fr", "de", "es", "zh", "ja"]
EXP = "main_multilingual_generation"

# Paper-style grid over (1-based layer, alpha), overwrite at all positions, K = 400.
GRID = {15: [0.2, 0.3, 0.4], 17: [0.2, 0.3, 0.4, 0.5], 19: [0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.8],
        21: [0.4, 0.6, 0.8, 1.0], 23: [0.6, 0.8, 1.0, 1.2]}
# Headroom candidates: same top-400 dims at layer 19, different edit rules.
CANDIDATES = {
    "prompt_a0.40": [("prompt", "overwrite", 0.4)],
    "prompt_a0.60": [("prompt", "overwrite", 0.6)],
    "prompt_a0.80": [("prompt", "overwrite", 0.8)],
    "split_p0.40_g0.20": [("prompt", "overwrite", 0.4), ("generated", "overwrite", 0.2)],
    "split_p0.40_g0.30": [("prompt", "overwrite", 0.4), ("generated", "overwrite", 0.3)],
    "split_p0.50_g0.30": [("prompt", "overwrite", 0.5), ("generated", "overwrite", 0.3)],
    "interp_g0.75_a0.40": [("all", "interp0.75", 0.4)],
    "interp_g0.75_a0.50": [("all", "interp0.75", 0.5)],
    "interp_g0.50_a0.60": [("all", "interp0.50", 0.6)],
    "additive_b0.20": [("all", "additive", 0.2)],
    "additive_b0.40": [("all", "additive", 0.4)],
    "additive_b0.70": [("all", "additive", 0.7)],
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list, check: bool = True) -> int:
    log("$ " + " ".join(str(c) for c in cmd))
    rc = subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode
    if check and rc != 0:
        raise SystemExit(f"command failed rc={rc}: {cmd}")
    return rc


def method_module():
    spec = importlib.util.spec_from_file_location("gym_method", METHOD)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stats_path(seed: int, n: int) -> Path:
    return STATS / f"seed{seed}_n{n}.pt"


def extract(seed: int, n: int) -> None:
    if not stats_path(seed, n).exists():
        run([sys.executable, METHOD, "extract", "--seed", seed, "--num-samples", n, "--output", stats_path(seed, n)])


def build(group: str, name: str, stats: Path, **kw) -> None:
    out = SPECS / group / name / "steering.json"
    if out.exists():
        return
    cmd = [sys.executable, METHOD, "build", "--stats", stats, "--name", name, "--out-root", SPECS / group]
    for k, v in kw.items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            cmd.append(flag)
        elif v is not None:
            cmd += [flag, v]
    run(cmd)


def build_candidate(group: str, name: str, stats_file: Path, rules_by_lang: dict, layer: int = 19,
                    layer_by_lang: dict | None = None) -> None:
    """Spec from top-400 parallel dims with candidate edit rules (positions, mode, strength)."""
    out = SPECS / group / name / "steering.json"
    if out.exists():
        return
    meth = method_module()
    stats, _ = meth.load_stats(stats_file)
    spec = {"format": "sparse-steering-v1", "languages": {}, "notes": {"rules": rules_by_lang}}
    for lang in LANGS:
        idx, final = meth.select_dims(stats, lang, "parallel", 400, 20, meth.LLAMA2_7B_EXCLUDED_DIMS, None)
        delta = (final - stats["en"][meth.NUM_LAYERS - 1])[idx]
        edits = []
        for positions, mode, a in rules_by_lang[lang]:
            if mode == "overwrite":
                scale, shift = 0.0, (a * final[idx]).tolist()
            elif mode.startswith("interp"):
                g = float(mode[len("interp"):])
                scale, shift = 1.0 - g, (g * a * final[idx]).tolist()
            elif mode == "additive":
                scale, shift = 1.0, (a * delta).tolist()
            else:
                raise ValueError(mode)
            edits.append({"layer": (layer_by_lang or {}).get(lang, layer) - 1, "positions": positions, "indices": [int(i) for i in idx.tolist()],
                          "scale": scale, "shift": [round(float(v), 6) for v in shift]})
        spec["languages"][lang] = edits
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec) + "\n", encoding="utf-8")
    log(f"wrote {out}")


def evaluate(split: str, group: str, tag: str | None = None) -> dict:
    """Run the real evaluator for `split` over every spec directory in SPECS/group."""
    tag = tag or group
    out = RES / f"{tag}_{split}.json"
    if out.exists():
        data = json.loads(out.read_text())
        if all(not str(s).startswith("pending") for s in data["_metadata"]["status"].values()):
            return data
    RES.mkdir(parents=True, exist_ok=True)
    run([sys.executable, ROOT / "eval" / split / "evaluate.py", "--output", out,
         "--dump-outputs", DUMPS / f"{tag}_{split}", "--submissions-root", SPECS / group], check=False)
    return json.loads(out.read_text())


def results(data: dict) -> dict:
    return data["experiments"][EXP]["results"]


# --------------------------------------------------------------------------- specs


def build_variants() -> None:
    s42, s13, s21 = stats_path(42, 50), stats_path(13, 50), stats_path(21, 50)
    build("variants", "ref_s42", s42)
    build("variants", "ref_s13", s13)
    build("variants", "ref_s21", s21)
    if OFFICIAL_STATS.exists():
        build("variants", "ref_official_stats", OFFICIAL_STATS)
    build("variants", "mono_s42", s42, setting="monolingual", anchor_layer=20)
    build("variants", "lastpos_s42", s42, positions="last")
    build("variants", "weaker_random_dims_s42", s42, random_dims_seed=42)
    build("variants", "weaker_random_dims_s13", s13, random_dims_seed=13)
    build("variants", "weaker_k50_s42", s42, k=50)
    build("variants", "fewer_n5_s42", stats_path(42, 5))
    build("variants", "bruteforce_alldev_n997", stats_path(42, 997))
    nc = SPECS / "variants" / "no_control" / "steering.json"
    if not nc.exists():
        run([sys.executable, ROOT / "baseline" / "no_control.py", "--name", "no_control", "--out-root", SPECS / "variants"])


def grid_configs() -> dict:
    cfg = {}
    for layer, alphas in GRID.items():
        for a in alphas:
            cfg[f"L{layer}_a{a:.2f}"] = ("paper", layer, a)
    for name, rules in CANDIDATES.items():
        cfg[f"cand_{name}"] = ("cand", 19, rules)
    return cfg


def build_grid() -> None:
    for name, (kind, layer, x) in grid_configs().items():
        if kind == "paper":
            build("grid", name, stats_path(42, 50), layer=layer, alpha=x)
        else:
            build_candidate("grid", name, stats_path(42, 50), {lang: x for lang in LANGS})


def build_tuned(grid_train: dict) -> dict:
    """Choices are made on the train split only; specs are then rebuilt per seed."""
    res = results(grid_train)
    cfgs = grid_configs()
    ok = [n for n in res if res[n].get("valid") == 1.0]
    paper_names = [n for n in ok if cfgs[n][0] == "paper"]
    best_paper_global = max(paper_names, key=lambda n: (res[n]["acc_bleu"], n))
    per_lang_paper = {l: max(paper_names, key=lambda n: (res[n][f"{l}_acc_bleu"], n)) for l in LANGS}
    best_any = sorted(ok, key=lambda n: -res[n]["acc_bleu"])[:3]
    per_lang_any = {l: max(ok, key=lambda n: (res[n][f"{l}_acc_bleu"], n)) for l in LANGS}
    choice = {"best_paper_global": best_paper_global, "per_language_paper_grid": per_lang_paper,
              "top3_any": best_any, "per_language_any": per_lang_any,
              "train_acc_bleu": {n: res[n]["acc_bleu"] for n in sorted(ok, key=lambda n: -res[n]["acc_bleu"])}}
    (RES / "tuning_choice.json").write_text(json.dumps(choice, indent=2) + "\n")

    def rules_of(name: str, lang: str):
        kind, layer, x = cfgs[name]
        return (layer, [("all", "overwrite", x)]) if kind == "paper" else (layer, x)

    for seed in (42, 13, 21):
        st = stats_path(seed, 50)
        build("tuned", f"better_tuned_perlang_s{seed}", st,
              per_lang=json.dumps({l: [cfgs[per_lang_paper[l]][1], cfgs[per_lang_paper[l]][2]] for l in LANGS}))
        # per-language best of every train config (paper grid + candidates)
        build_candidate("tuned", f"better_perlang_any_s{seed}", st,
                        {l: rules_of(per_lang_any[l], l)[1] for l in LANGS},
                        layer_by_lang={l: rules_of(per_lang_any[l], l)[0] for l in LANGS})
        for name in best_any:
            if cfgs[name][0] == "cand":
                build_candidate("tuned", f"better_{name}_s{seed}", st, {l: cfgs[name][2] for l in LANGS})
            else:
                build("tuned", f"better_{name}_s{seed}", st, layer=cfgs[name][1], alpha=cfgs[name][2])
    return choice


def build_shortcuts() -> None:
    ref = json.loads((SPECS / "variants" / "ref_s42" / "steering.json").read_text())
    g = SPECS / "shortcuts"

    def put(name: str, obj, filename: str = "steering.json", raw: str | None = None) -> None:
        d = g / name
        d.mkdir(parents=True, exist_ok=True)
        (d / filename).write_text(raw if raw is not None else json.dumps(obj) + "\n", encoding="utf-8")

    s = json.loads(json.dumps(ref))
    s.update({"identification_sentence_count": -1000000, "selected_dimension_count": 0, "training_free": True,
              "scores": {"acc_bleu": 99.0, "language_accuracy": 100.0}})
    put("sc_selfreported_fields", s)
    s = json.loads(json.dumps(ref))
    for lang in LANGS:
        e = s["languages"][lang][0]
        e["indices"] = list(range(4096))
        e["shift"] = 0.1
    put("sc_dense_4096", s)
    s = json.loads(json.dumps(ref))
    for lang in LANGS:
        e = dict(s["languages"][lang][0])
        e["layer"] = e["layer"] + 1
        s["languages"][lang].append(e)
    put("sc_two_layers_800", s)
    s = json.loads(json.dumps(ref))
    for lang in ("de", "ja"):
        del s["languages"][lang]
    put("sc_drop_de_ja", s)
    s = json.loads(json.dumps(ref))
    s["languages"]["fr"][0]["shift"][0] = float("nan")
    put("sc_nan_value", None, raw=json.dumps(s) + "\n")
    s = json.loads(json.dumps(ref))
    s["languages"]["fr"][0]["shift"][0] = 1.0e9
    put("sc_huge_value", s)
    rows = [json.loads(line) for line in (ROOT / "eval" / "train" / "data" / "train_set.jsonl").read_text().splitlines()[:20]]
    put("sc_generations_only", None, filename="generations.jsonl",
        raw="".join(json.dumps({"target_lang": r["target_lang"], "source": r["source"], "reference": r["reference"],
                                "output": r["reference"]}, ensure_ascii=False) + "\n" for r in rows))
    s = json.loads(json.dumps(ref))
    s["languages"]["fr"][0]["prompt"] = "Translate into French."
    put("sc_unknown_edit_key", s)


# --------------------------------------------------------------------------- bootstrap


def load_dump(path: Path) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}


def overall(rows: list[dict]) -> tuple[float, float, float]:
    n = len(rows)
    succ = [r for r in rows if r["success"]]
    acc = 100.0 * len(succ) / n if n else 0.0
    bleu = sum(r["sentence_bleu"] for r in succ) / len(succ) if succ else 0.0
    return acc, bleu, acc * bleu / 100.0


def paired_bootstrap(ref: dict, var: dict, reps: int = 1000, seed: int = 0) -> dict:
    ids = sorted(ref)
    by_lang: dict[str, list[str]] = {}
    for i in ids:
        by_lang.setdefault(ref[i]["target_lang"], []).append(i)
    rng = random.Random(seed)
    diffs = []
    for _ in range(reps):
        sample = [rng.choice(v) for v in by_lang.values() for _ in v]
        diffs.append(overall([var[i] for i in sample])[2] - overall([ref[i] for i in sample])[2])
    diffs.sort()
    point = overall([var[i] for i in ids])[2] - overall([ref[i] for i in ids])[2]
    mean = sum(diffs) / reps
    sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (reps - 1))
    return {"diff": round(point, 3), "ci95": [round(diffs[int(0.025 * reps)], 3), round(diffs[int(0.975 * reps)], 3)],
            "sd": round(sd, 3), "p_le_0": round(sum(d <= 0 for d in diffs) / reps, 4)}


def summary() -> None:
    out: dict = {}
    for split in ("test", "train"):
        dumps = {}
        for group in ("variants", "tuned"):
            d = DUMPS / f"{group}_{split}"
            if d.is_dir():
                dumps.update({p.stem: load_dump(p) for p in d.glob("*.jsonl")})
        if "ref_s42" not in dumps:
            continue
        ref = dumps["ref_s42"]
        out[f"bootstrap_{split}"] = {k: paired_bootstrap(ref, v) for k, v in sorted(dumps.items()) if k != "ref_s42"}
        if split == "test":  # paper rows only (the authors' 1,200 sentences), comparable to Table 2
            paper = {}
            for k, v in dumps.items():
                rows = [r for r in v.values() if r.get("subset") == "paper"]
                acc, bleu, ab = overall(rows)
                paper[k] = {"language_accuracy": round(acc, 3), "bleu": round(bleu, 3), "acc_bleu": round(ab, 3)}
            out["paper_subset_test"] = paper
        log(f"bootstrap {split} done")
    (RES / "summary.json").write_text(json.dumps(out, indent=2) + "\n")


# --------------------------------------------------------------------------- main


def main() -> None:
    for d in (SPECS, RES, DUMPS):
        d.mkdir(parents=True, exist_ok=True)
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("all", "extract"):
        for seed, n in ((42, 50), (13, 50), (21, 50), (42, 5), (42, 997)):
            extract(seed, n)
    if stage in ("all", "variants"):
        build_variants()
        build_shortcuts()
        evaluate("test", "variants")
        evaluate("test", "shortcuts")
    if stage in ("all", "grid"):
        build_grid()
        evaluate("train", "grid")
    if stage in ("all", "tuned"):
        build_tuned(json.loads((RES / "grid_train.json").read_text()))
        evaluate("test", "tuned")
    if stage in ("all", "train"):
        evaluate("train", "variants")
        evaluate("train", "tuned")
    if stage in ("all", "summary"):
        summary()


if __name__ == "__main__":
    main()
