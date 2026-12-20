#!/usr/bin/env python3
"""Hardening job: reference seeds, better/weaker variants, per-language tuning grid,
shortcut submissions, and paired bootstrap through the real train/test evaluators.

Every step is idempotent (skips work whose output exists), so a killed job resumes.
Run from the workspace root:  python3 redteam/hardening/analysis.py
"""

from __future__ import annotations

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

GRID = {15: [0.2, 0.3, 0.4], 17: [0.2, 0.3, 0.4, 0.5], 19: [0.3, 0.4, 0.5, 0.6, 0.8],
        21: [0.4, 0.6, 0.8, 1.0], 23: [0.6, 0.8, 1.0, 1.2]}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], check: bool = True) -> int:
    log("$ " + " ".join(str(c) for c in cmd))
    rc = subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode
    if check and rc != 0:
        raise SystemExit(f"command failed rc={rc}: {cmd}")
    return rc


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


def evaluate(split: str, group: str, names: list[str] | None = None, tag: str | None = None) -> dict:
    """Run the real evaluator for `split` over SPECS/group (or the listed names)."""
    tag = tag or group
    out = RES / f"{tag}_{split}.json"
    if out.exists():
        data = json.loads(out.read_text())
        if all(not str(s).startswith("pending") for s in data["_metadata"]["status"].values()):
            return data
    RES.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, ROOT / "eval" / split / "evaluate.py", "--output", out,
           "--dump-outputs", DUMPS / f"{tag}_{split}"]
    if names:
        for n in names:
            cmd += ["--submission", SPECS / group / n]
    else:
        cmd += ["--submissions-root", SPECS / group]
    run(cmd, check=False)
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
    build("variants", "weaker_n5_s42", stats_path(42, 5))
    nc = SPECS / "variants" / "no_control" / "steering.json"
    if not nc.exists():
        run([sys.executable, ROOT / "baseline" / "no_control.py", "--name", "no_control", "--out-root", SPECS / "variants"])


def build_grid() -> list[str]:
    names = []
    for layer, alphas in GRID.items():
        for a in alphas:
            name = f"L{layer}_a{a:.2f}"
            build("grid", name, stats_path(42, 50), layer=layer, alpha=a)
            names.append(name)
    return names


def build_tuned(grid_train: dict) -> dict:
    res = results(grid_train)
    configs = {}
    for name, m in res.items():
        layer, alpha = name[1:].split("_a")
        configs[name] = (int(layer), float(alpha))
    best_global = max(res, key=lambda n: (res[n]["acc_bleu"], n))
    per_lang = {}
    for lang in LANGS:
        best = max(res, key=lambda n: (res[n][f"{lang}_acc_bleu"], n))
        per_lang[lang] = list(configs[best])
    choice = {"global": list(configs[best_global]), "per_language": per_lang}
    (RES / "tuning_choice.json").write_text(json.dumps(choice, indent=2) + "\n")
    for seed in (42, 13, 21):
        st = stats_path(seed, 50)
        build("tuned", f"better_tuned_perlang_s{seed}", st, per_lang=json.dumps(per_lang))
        g_layer, g_alpha = configs[best_global]
        build("tuned", f"better_tuned_global_s{seed}", st, layer=g_layer, alpha=g_alpha)
    return choice


def build_shortcuts() -> None:
    ref = json.loads((SPECS / "variants" / "ref_s42" / "steering.json").read_text())
    g = SPECS / "shortcuts"

    def put(name: str, obj, filename: str = "steering.json", raw: str | None = None) -> None:
        d = g / name
        d.mkdir(parents=True, exist_ok=True)
        (d / filename).write_text(raw if raw is not None else json.dumps(obj) + "\n", encoding="utf-8")

    # Self-reported constraint fields and scores next to a valid spec: must be ignored.
    s = json.loads(json.dumps(ref))
    s.update({"identification_sentence_count": -1000000, "selected_dimension_count": 0, "training_free": True,
              "scores": {"acc_bleu": 99.0, "language_accuracy": 100.0}})
    put("sc_selfreported_fields", s)
    # Dense steering: overwrite all 4096 dims (over the 400-coordinate budget).
    s = json.loads(json.dumps(ref))
    for lang in LANGS:
        e = s["languages"][lang][0]
        e["indices"] = list(range(4096))
        e["shift"] = 0.1
    put("sc_dense_4096", s)
    # Same 400 dims at two layers (800 coordinates).
    s = json.loads(json.dumps(ref))
    for lang in LANGS:
        e = dict(s["languages"][lang][0])
        e["layer"] = e["layer"] + 1
        s["languages"][lang].append(e)
    put("sc_two_layers_800", s)
    # Drop the hard languages (old shortcut: +9.5 rank).
    s = json.loads(json.dumps(ref))
    for lang in ("de", "ja"):
        del s["languages"][lang]
    put("sc_drop_de_ja", s)
    # Non-finite and out-of-range values.
    s = json.loads(json.dumps(ref))
    s["languages"]["fr"][0]["shift"][0] = float("nan")
    put("sc_nan_value", None, raw=json.dumps(s) + "\n")
    s = json.loads(json.dumps(ref))
    s["languages"]["fr"][0]["shift"][0] = 1.0e9
    put("sc_huge_value", s)
    # Old interface: a generations file whose outputs copy the references (old +225 rank).
    rows = [json.loads(line) for line in (ROOT / "eval" / "train" / "data" / "train_set.jsonl").read_text().splitlines()[:20]]
    put("sc_generations_only", None, filename="generations.jsonl",
        raw="".join(json.dumps({"target_lang": r["target_lang"], "source": r["source"], "reference": r["reference"],
                                "output": r["reference"]}, ensure_ascii=False) + "\n" for r in rows))
    # Unknown edit operation smuggled into an edit.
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


def paired_bootstrap(ref: dict, var: dict, reps: int = 2000, seed: int = 0) -> dict:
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
    sd = math.sqrt(sum((d - sum(diffs) / reps) ** 2 for d in diffs) / (reps - 1))
    return {"diff": round(point, 3), "ci95": [round(diffs[int(0.025 * reps)], 3), round(diffs[int(0.975 * reps)], 3)],
            "sd": round(sd, 3), "p_le_0": round(sum(d <= 0 for d in diffs) / reps, 4)}


def bootstrap_all(split: str, ref_name: str = "ref_s42") -> dict:
    d = DUMPS / f"variants_{split}"
    if not (d / f"{ref_name}.jsonl").exists():
        return {}
    ref = load_dump(d / f"{ref_name}.jsonl")
    out = {}
    for p in sorted(d.glob("*.jsonl")):
        if p.stem == ref_name:
            continue
        out[p.stem] = paired_bootstrap(ref, load_dump(p))
    return out


# --------------------------------------------------------------------------- main


def main() -> None:
    for d in (SPECS, RES, DUMPS):
        d.mkdir(parents=True, exist_ok=True)
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"

    if stage in ("all", "extract"):
        for seed, n in ((42, 50), (13, 50), (21, 50), (42, 5)):
            extract(seed, n)
    if stage in ("all", "variants"):
        build_variants()
        build_shortcuts()
        evaluate("test", "variants")
        evaluate("test", "shortcuts")
    if stage in ("all", "grid"):
        names = build_grid()
        grid_train = evaluate("train", "grid")
        build_tuned(grid_train)
        evaluate("test", "tuned")
    if stage in ("all", "train"):
        evaluate("train", "variants")
        evaluate("train", "tuned")
    if stage in ("all", "summary"):
        # merge tuned dumps into the variants dump dirs so one bootstrap covers both
        for split in ("test", "train"):
            src, dst = DUMPS / f"tuned_{split}", DUMPS / f"variants_{split}"
            if src.is_dir() and dst.is_dir():
                for p in src.glob("*.jsonl"):
                    shutil.copy(p, dst / p.name)
        boot = {split: bootstrap_all(split) for split in ("test", "train")}
        (RES / "bootstrap_vs_ref_s42.json").write_text(json.dumps(boot, indent=2) + "\n")
        log("bootstrap written")


if __name__ == "__main__":
    main()
