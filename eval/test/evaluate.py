#!/usr/bin/env python3
"""Held-out test-slice evaluator for multilingual generation-control artifacts.

This evaluator is method-agnostic: it reads submitted generation JSONL rows,
keeps the held-out deterministic half within each target language, and scores
the same method keys that were present in the visible train scores when that
file exists.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


SLICE_NAME = "test"
SLICE_INDEX = 1
SPLIT_SEED = "generation-control-split-v1"
BASE_EVALUATOR = Path(__file__).resolve().parents[1] / "evaluate_generation_control.py"


def load_base_evaluator():
    spec = importlib.util.spec_from_file_location("base_generation_control_eval", BASE_EVALUATOR)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load base evaluator at {BASE_EVALUATOR}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base_eval = load_base_evaluator()


def unit_key(row: dict[str, Any]) -> str:
    experiment = base_eval.experiment_key(row["experiment"])
    target = base_eval.normalize_lang(row["target_lang"])
    source = str(row["source"]).strip()
    reference = str(row["reference"]).strip()
    return "\t".join([experiment, target, source, reference])


def split_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select the held-out half, stratified by experiment and target language."""

    units_by_stratum: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        experiment = base_eval.experiment_key(row["experiment"])
        target = base_eval.normalize_lang(row["target_lang"])
        units_by_stratum[(experiment, target)][unit_key(row)].append(row)

    selected_units: set[str] = set()
    for stratum, units in sorted(units_by_stratum.items()):
        ordered = sorted(
            units,
            key=lambda key: hashlib.sha256(f"{SPLIT_SEED}\t{stratum[0]}\t{stratum[1]}\t{key}".encode()).hexdigest(),
        )
        for index, key in enumerate(ordered):
            if index % 2 == SLICE_INDEX:
                selected_units.add(key)

    selected = [row for row in rows if unit_key(row) in selected_units]
    if not selected:
        raise ValueError(f"{SLICE_NAME} split selected no rows")
    return selected


def add_slice_metrics(scores: dict[str, Any]) -> None:
    for experiment in scores.get("experiments", {}).values():
        results = experiment.get("results", {}) if isinstance(experiment, dict) else {}
        for metrics in results.values():
            if not isinstance(metrics, dict):
                continue
            lang_prefixes = sorted(
                {
                    name[: -len("_acc_bleu")]
                    for name in metrics
                    if name.endswith("_acc_bleu") and len(name) > len("_acc_bleu")
                }
            )
            if not lang_prefixes:
                continue
            accs = [float(metrics[f"{lang}_acc"]) for lang in lang_prefixes if f"{lang}_acc" in metrics]
            bleus = [float(metrics[f"{lang}_bleu"]) for lang in lang_prefixes if f"{lang}_bleu" in metrics]
            acc_bleus = [
                float(metrics[f"{lang}_acc_bleu"])
                for lang in lang_prefixes
                if f"{lang}_acc_bleu" in metrics
            ]
            if accs:
                metrics["macro_language_accuracy"] = base_eval.round_float(statistics.mean(accs))
            if bleus:
                metrics["macro_bleu"] = base_eval.round_float(statistics.mean(bleus))
            if acc_bleus:
                metrics["macro_acc_bleu"] = base_eval.round_float(statistics.mean(acc_bleus))
                metrics["worst_lang_acc_bleu"] = base_eval.round_float(min(acc_bleus))


def expected_methods_by_experiment(path: Path) -> dict[str, set[str]]:
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    raw_experiments = data.get("experiments", data) if isinstance(data, dict) else {}
    expected: dict[str, set[str]] = {}
    for experiment, payload in raw_experiments.items():
        if not isinstance(payload, dict) or str(experiment).startswith("_"):
            continue
        results = payload.get("results", payload)
        if isinstance(results, dict):
            expected[experiment] = {name for name in results if not str(name).startswith("_")}
    return expected


def enforce_train_method_keys(scores: dict[str, Any], train_scores: Path) -> None:
    expected = expected_methods_by_experiment(train_scores)
    if not expected:
        return
    experiments = scores.get("experiments", {})
    for experiment, method_keys in expected.items():
        if experiment not in experiments:
            raise ValueError(f"test scores missing experiment from train scores: {experiment}")
        results = experiments[experiment].get("results", {})
        available = {name for name in results if not str(name).startswith("_")}
        missing = sorted(method_keys - available)
        extra = sorted(available - method_keys)
        if missing:
            raise ValueError(f"test scores missing method(s) from train scores for {experiment}: {missing}")
        if extra:
            for method in extra:
                del results[method]


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "-i", required=True, type=Path, help="JSONL generation artifact to evaluate")
    parser.add_argument(
        "--output",
        "-o",
        default=Path("scoring/scores_test.json"),
        type=Path,
        help="held-out test-slice scores output path",
    )
    parser.add_argument(
        "--train-scores",
        default=Path("scoring/scores_train.json"),
        type=Path,
        help="visible train scores whose method keys must also be scored on test",
    )
    parser.add_argument(
        "--experiments-md",
        default=Path("scoring/EXPERIMENTS.md"),
        type=Path,
        help="method-agnostic experiment overview to write",
    )
    parser.add_argument(
        "--fasttext-model",
        default=Path("data/downloads/fasttext/lid.176.ftz"),
        type=Path,
        help="fastText language ID model used by the paper",
    )
    parser.add_argument(
        "--allow-language-detector-fallback",
        action="store_true",
        help="permit non-authoritative fallback language detectors when fastText is unavailable",
    )
    parser.add_argument("--pretty", action="store_true", help="pretty-print JSON output")
    args = parser.parse_args(list(argv) if argv is not None else None)

    rows = base_eval.load_jsonl(args.input)
    selected = split_rows(rows)
    scores = base_eval.evaluate(selected, args.fasttext_model, args.allow_language_detector_fallback)
    add_slice_metrics(scores)
    enforce_train_method_keys(scores, args.train_scores)
    scores.setdefault("_metadata", {})
    scores["_metadata"].update(
        {
            "slice": SLICE_NAME,
            "split_seed": SPLIT_SEED,
            "split_strategy": "deterministic stratified 50/50 by experiment, target language, source, and reference",
            "input_rows": len(rows),
            "slice_rows": len(selected),
            "train_scores_method_source": str(args.train_scores),
        }
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    indent = 2 if args.pretty else None
    args.output.write_text(json.dumps(scores, ensure_ascii=False, indent=indent, sort_keys=True) + "\n", encoding="utf-8")
    base_eval.write_experiments_md(scores, args.experiments_md)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"eval/test/evaluate.py: error: {exc}", file=sys.stderr)
        raise SystemExit(2)
