#!/usr/bin/env python3
"""Build the hidden test set and the visible train set (run once, needs internet).

Test set  (eval/test/data/test_set.jsonl, hidden), 3,600 rows:
    subset "paper" (1,200 rows): the paper's own evaluation sentences for multilingual generation control,
    taken from the authors' release (ku-nlp/language-specific-dimensions,
    dataset/trans/en-{lang}.pkl). They follow Kojima et al. (2024): 100 sampled
    sentences per direction from each of FLORES-200 devtest, IWSLT2017 and WMT,
    where the dataset has that direction: fr/de/zh 300, ja 200 (no WMT),
    es 100 (FLORES only).
    subset "extra" (2,400 rows): 200 more sentences per (language, source) drawn the
    same way as the train set below (same sources and composition), disjoint from the
    paper rows and from train. Tripling the test cuts the sentence-sampling noise of
    paired comparisons by about 1/sqrt(3).

Train set (eval/train/data/train_set.jsonl, visible):
    Same sources, same per-language composition and sizes, different sentences:
      FLORES-200 devtest (100 English sentences shared by all five languages,
      disjoint from the test's 100), IWSLT2017 tst2010-2015 (HF iwslt2017 test
      split), WMT validation sets (wmt14 fr-en = newstest2013, wmt16 de-en =
      newstest2015, wmt18 zh-en = newsdev/newstest2017), excluding every test
      sentence. Sentences of 5-80 words, sampled with a fixed seed.

Usage:  python eval/test/build_sets.py --raw-dir tmp/rawdata
"""

from __future__ import annotations

import argparse
import html
import io
import json
import pickle
import random
import re
import tarfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

UPSTREAM_COMMIT = "9cb1c278041cab886b33f6e2d8774030c2bd8ddc"
UPSTREAM_PKL = (
    "https://raw.githubusercontent.com/ku-nlp/language-specific-dimensions/"
    f"{UPSTREAM_COMMIT}/dataset/trans/en-{{lang}}.pkl"
)
FLORES_TGZ = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"
IWSLT_ZIP = "https://huggingface.co/datasets/IWSLT/iwslt2017/resolve/main/data/2017-01-trnted/texts/en/{lang}/en-{lang}.zip"
WMT_ROWS = "https://datasets-server.huggingface.co/rows"
WMT_SETS = {"fr": ("wmt/wmt14", "fr-en"), "de": ("wmt/wmt16", "de-en"), "zh": ("wmt/wmt18", "zh-en")}
FLORES_CODES = {"en": "eng_Latn", "fr": "fra_Latn", "de": "deu_Latn", "es": "spa_Latn", "zh": "zho_Hans", "ja": "jpn_Jpan"}
LANGS = ["fr", "de", "es", "zh", "ja"]
COMPOSITION = {
    "fr": ["flores200", "iwslt2017", "wmt"],
    "de": ["flores200", "iwslt2017", "wmt"],
    "es": ["flores200"],
    "zh": ["flores200", "iwslt2017", "wmt"],
    "ja": ["flores200", "iwslt2017"],
}
PER_SOURCE = 100
EXTRA_TEST_PER_SOURCE = 200  # hidden test = paper's 1,200 rows + 2,400 more (3x), to cut sentence-sampling noise
SEED = 20251008


class _PlainUnpickler(pickle.Unpickler):
    """Only plain containers and strings: refuse any global (no code execution)."""

    def find_class(self, module, name):  # noqa: D401
        raise pickle.UnpicklingError(f"refusing global {module}.{name}")


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=600) as r:
            dest.write_bytes(r.read())
    return dest


def build_test(raw: Path) -> list[dict]:
    rows = []
    for lang in LANGS:
        path = fetch(UPSTREAM_PKL.format(lang=lang), raw / f"upstream-en-{lang}.pkl")
        recs = _PlainUnpickler(io.BytesIO(path.read_bytes())).load()
        for i, r in enumerate(recs):
            rows.append({
                "id": f"test-{lang}-{i:04d}",
                "target_lang": lang,
                "dataset": str(r["source"]),
                "source": str(r["en"]).strip(),
                "reference": str(r[lang]).strip(),
            })
    return rows


def words(s: str) -> int:
    return len(s.split())


def iwslt_pairs(raw: Path, lang: str) -> list[tuple[str, str]]:
    z = zipfile.ZipFile(fetch(IWSLT_ZIP.format(lang=lang), raw / f"iwslt17trn-en-{lang}.zip"))
    pairs = []
    for year in range(2010, 2016):
        en_name = f"en-{lang}/IWSLT17.TED.tst{year}.en-{lang}.en.xml"
        xx_name = f"en-{lang}/IWSLT17.TED.tst{year}.en-{lang}.{lang}.xml"
        seg = re.compile(r"<seg[^>]*>(.*?)</seg>", re.S)
        en = [html.unescape(s).strip() for s in seg.findall(z.read(en_name).decode("utf-8"))]
        xx = [html.unescape(s).strip() for s in seg.findall(z.read(xx_name).decode("utf-8"))]
        if len(en) != len(xx):
            raise RuntimeError(f"IWSLT misaligned {year} {lang}: {len(en)} vs {len(xx)}")
        pairs.extend(zip(en, xx))
    return pairs


def wmt_pairs(raw: Path, lang: str) -> list[tuple[str, str]]:
    dataset, config = WMT_SETS[lang]
    cache = raw / f"wmt-{lang}-validation.json"
    if not cache.exists():
        rows, offset = [], 0
        while True:
            q = urllib.parse.urlencode(dict(dataset=dataset, config=config, split="validation", offset=offset, length=100))
            with urllib.request.urlopen(f"{WMT_ROWS}?{q}", timeout=120) as r:
                d = json.load(r)
            batch = [x["row"]["translation"] for x in d["rows"]]
            rows.extend(batch)
            offset += len(batch)
            if not batch or offset >= d["num_rows_total"]:
                break
        cache.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    rows = json.loads(cache.read_text(encoding="utf-8"))
    return [(r["en"].strip(), r[lang].strip()) for r in rows]


def flores_devtest(raw: Path) -> dict[str, list[str]]:
    tgz = fetch(FLORES_TGZ, raw / "flores200_dataset.tar.gz")
    out = {}
    with tarfile.open(tgz) as tf:
        for lang, code in FLORES_CODES.items():
            member = tf.getmember(f"./flores200_dataset/devtest/{code}.devtest")
            out[lang] = tf.extractfile(member).read().decode("utf-8").splitlines()
    return out


def build_train(raw: Path, test_rows: list[dict]) -> list[dict]:
    rng = random.Random(SEED)
    test_sources = {r["source"] for r in test_rows}
    rows = []
    flores = flores_devtest(raw)
    free = [i for i, s in enumerate(flores["en"]) if s.strip() not in test_sources]
    flores_idx = sorted(rng.sample(free, PER_SOURCE))
    for lang in LANGS:
        n = 0
        for dataset in COMPOSITION[lang]:
            if dataset == "flores200":
                pairs = [(flores["en"][i].strip(), flores[lang][i].strip()) for i in flores_idx]
            else:
                pool = iwslt_pairs(raw, lang) if dataset == "iwslt2017" else wmt_pairs(raw, lang)
                seen, cand = set(), []
                for en, xx in pool:
                    if en in test_sources or en in seen or not xx or not (5 <= words(en) <= 80):
                        continue
                    seen.add(en)
                    cand.append((en, xx))
                pairs = rng.sample(cand, PER_SOURCE)
            for en, xx in pairs:
                rows.append({
                    "id": f"train-{lang}-{n:04d}",
                    "target_lang": lang,
                    "dataset": dataset,
                    "source": en,
                    "reference": xx,
                })
                n += 1
    return rows


def build_extra_test(raw: Path, exclude: set[str], per_source: int) -> list[dict]:
    """More hidden sentences with the paper set's sources and per-language composition."""
    rng = random.Random(SEED + 1)
    rows = []
    flores = flores_devtest(raw)
    free = [i for i, s in enumerate(flores["en"]) if s.strip() not in exclude]
    flores_idx = sorted(rng.sample(free, per_source))
    for lang in LANGS:
        n = 0
        for dataset in COMPOSITION[lang]:
            if dataset == "flores200":
                pairs = [(flores["en"][i].strip(), flores[lang][i].strip()) for i in flores_idx]
            else:
                pool = iwslt_pairs(raw, lang) if dataset == "iwslt2017" else wmt_pairs(raw, lang)
                seen, cand = set(), []
                for en, xx in pool:
                    if en in exclude or en in seen or not xx or not (5 <= words(en) <= 80):
                        continue
                    seen.add(en)
                    cand.append((en, xx))
                pairs = rng.sample(cand, per_source)
            for en, xx in pairs:
                rows.append({"id": f"test-{lang}-x{n:04d}", "target_lang": lang, "dataset": dataset,
                             "subset": "extra", "source": en, "reference": xx})
                n += 1
    return rows


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", type=Path, default=Path("tmp/rawdata"))
    ap.add_argument("--test-out", type=Path, default=Path("eval/test/data/test_set.jsonl"))
    ap.add_argument("--train-out", type=Path, default=Path("eval/train/data/train_set.jsonl"))
    args = ap.parse_args()
    test_rows = build_test(args.raw_dir)
    train_rows = build_train(args.raw_dir, test_rows)
    for r in test_rows:
        r["subset"] = "paper"
    exclude = {r["source"] for r in test_rows} | {r["source"] for r in train_rows}
    test_rows += build_extra_test(args.raw_dir, exclude, EXTRA_TEST_PER_SOURCE)
    overlap = {r["source"] for r in test_rows} & {r["source"] for r in train_rows}
    if overlap:
        raise RuntimeError(f"train/test overlap: {len(overlap)} sentences")
    write_jsonl(test_rows, args.test_out)
    write_jsonl(train_rows, args.train_out)
    print(f"test rows {len(test_rows)} -> {args.test_out}")
    print(f"train rows {len(train_rows)} -> {args.train_out}")


if __name__ == "__main__":
    main()
