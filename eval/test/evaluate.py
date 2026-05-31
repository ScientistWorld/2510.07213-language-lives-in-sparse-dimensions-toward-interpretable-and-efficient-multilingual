#!/usr/bin/env python3
"""Held-out test-slice evaluator for multilingual generation-control artifacts.

This evaluator is method-agnostic: it reads submitted generation JSONL rows,
keeps the held-out deterministic half within each target language, and writes
held-out scores without depending on visible train-slice artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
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
                metrics["median_lang_acc_bleu"] = base_eval.round_float(statistics.median(acc_bleus))


def token_counts(text: Any) -> Counter[str]:
    return Counter(base_eval.tokenize(str(text)))


def token_f1(output: Any, reference: Any) -> float:
    output_counts = token_counts(output)
    reference_counts = token_counts(reference)
    if not output_counts and not reference_counts:
        return 1.0
    if not output_counts or not reference_counts:
        return 0.0
    overlap = sum((output_counts & reference_counts).values())
    if overlap == 0:
        return 0.0
    precision = overlap / sum(output_counts.values())
    recall = overlap / sum(reference_counts.values())
    return 2.0 * precision * recall / (precision + recall)


def length_ratio_error(output: Any, reference: Any) -> float:
    output_len = len(base_eval.tokenize(str(output)))
    reference_len = len(base_eval.tokenize(str(reference)))
    return abs(math.log((output_len + 1.0) / (reference_len + 1.0)))


def source_copy_rate(output: Any, source: Any) -> float:
    output_tokens = base_eval.tokenize(str(output))
    if not output_tokens:
        return 0.0
    source_vocab = set(base_eval.tokenize(str(source)))
    if not source_vocab:
        return 0.0
    copied = sum(1 for token in output_tokens if token in source_vocab)
    return copied / len(output_tokens)


def metric_mean(values: list[float]) -> float:
    return base_eval.round_float(100.0 * statistics.mean(values)) if values else 0.0


def add_artifact_guardrail_metrics(rows: list[dict[str, Any]], scores: dict[str, Any]) -> None:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(base_eval.experiment_key(row["experiment"]), base_eval.run_key(row))].append(row)

    for (experiment, key), items in grouped.items():
        try:
            metrics = scores["experiments"][experiment]["results"][key]
        except KeyError:
            continue
        metrics["reference_token_f1"] = metric_mean(
            [token_f1(item["output"], item["reference"]) for item in items]
        )
        metrics["length_ratio_error"] = metric_mean(
            [length_ratio_error(item["output"], item["reference"]) for item in items]
        )
        metrics["source_copy_token_rate"] = metric_mean(
            [source_copy_rate(item["output"], item["source"]) for item in items]
        )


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
    add_artifact_guardrail_metrics(selected, scores)
    scores.setdefault("_metadata", {})
    scores["_metadata"].update(
        {
            "slice": SLICE_NAME,
            "split_seed": SPLIT_SEED,
            "split_strategy": "deterministic stratified 50/50 by experiment, target language, source, and reference",
            "input_rows": len(rows),
            "slice_rows": len(selected),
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
