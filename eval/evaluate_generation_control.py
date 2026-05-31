#!/usr/bin/env python3
"""Method-agnostic evaluator for multilingual generation-control artifacts.

Expected input JSONL rows:
  experiment, method, model, target_lang, source, reference, output
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


LATIN_LANGS = {
    "af",
    "ca",
    "cs",
    "da",
    "de",
    "en",
    "es",
    "et",
    "fi",
    "fr",
    "hr",
    "hu",
    "id",
    "it",
    "nl",
    "no",
    "pl",
    "pt",
    "ro",
    "sk",
    "sl",
    "sv",
    "tr",
    "vi",
}

LANG_ALIASES = {
    "jp": "ja",
    "jpn": "ja",
    "ja-jp": "ja",
    "cn": "zh",
    "chi": "zh",
    "zho": "zh",
    "zh-cn": "zh",
    "zh-tw": "zh",
    "cmn": "zh",
    "eng": "en",
    "en-us": "en",
    "en-gb": "en",
    "fre": "fr",
    "fra": "fr",
    "ger": "de",
    "deu": "de",
    "spa": "es",
    "por": "pt",
    "ita": "it",
    "kor": "ko",
    "ko-kr": "ko",
}


def normalize_lang(lang: Any) -> str:
    value = str(lang or "").strip().lower().replace("_", "-")
    if not value:
        return "unknown"
    value = LANG_ALIASES.get(value, value)
    value = value.split("-", 1)[0]
    return LANG_ALIASES.get(value, value)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    required = {"experiment", "method", "model", "target_lang", "source", "reference", "output"}
    with path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            missing = sorted(required - set(row))
            if missing:
                raise ValueError(f"{path}:{line_no}: missing required fields: {', '.join(missing)}")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no JSONL rows found")
    return rows


def build_detector(fasttext_model: Path | None = None, allow_fallback: bool = False):
    if fasttext_model is not None:
        if not fasttext_model.exists():
            if not allow_fallback:
                raise FileNotFoundError(
                    f"fastText language ID model not found at {fasttext_model}. "
                    "Run scripts/download.sh, or pass --allow-language-detector-fallback "
                    "for non-authoritative debugging runs."
                )
        else:
            try:
                import fasttext  # type: ignore

                model = fasttext.load_model(str(fasttext_model))

                def detect_fasttext(text: str) -> str:
                    try:
                        labels, scores = model.predict((text or "").replace("\n", " "), k=1)
                    except Exception as exc:
                        raise RuntimeError(f"fastText language detection failed: {exc}") from exc
                    if not labels or not scores or float(scores[0]) < 0.5:
                        return "unknown"
                    return normalize_lang(str(labels[0]).replace("__label__", ""))

                return detect_fasttext, "fasttext_lid_176_threshold_0.5"
            except Exception as exc:
                if not allow_fallback:
                    raise RuntimeError(
                        "fastText language ID was requested but could not be loaded. "
                        "Ensure the fasttext Python package is installed and "
                        f"{fasttext_model} is valid."
                    ) from exc

    if not allow_fallback:
        raise RuntimeError(
            "No authoritative language detector is available. Provide --fasttext-model "
            "or pass --allow-language-detector-fallback for debugging only."
        )

    if fasttext_model is not None and fasttext_model.exists():
        try:
            import fasttext  # type: ignore

            model = fasttext.load_model(str(fasttext_model))

            def detect_fasttext(text: str) -> str:
                try:
                    labels, scores = model.predict((text or "").replace("\n", " "), k=1)
                except Exception:
                    return heuristic_language(text)
                if not labels or not scores or float(scores[0]) < 0.5:
                    return "unknown"
                return normalize_lang(str(labels[0]).replace("__label__", ""))

            return detect_fasttext, "fasttext_lid_176_threshold_0.5"
        except Exception:
            pass

    try:
        import cld3  # type: ignore

        def detect_cld3(text: str) -> str:
            result = cld3.get_language(text)
            if result is None or not result.language:
                return heuristic_language(text)
            return normalize_lang(result.language)

        return detect_cld3, "pycld3"
    except Exception:
        pass

    try:
        from langdetect import DetectorFactory, detect  # type: ignore

        DetectorFactory.seed = 0

        def detect_langdetect(text: str) -> str:
            try:
                return normalize_lang(detect(text))
            except Exception:
                return heuristic_language(text)

        return detect_langdetect, "langdetect"
    except Exception:
        pass

    try:
        import langid  # type: ignore

        def detect_langid(text: str) -> str:
            try:
                lang, _score = langid.classify(text)
                return normalize_lang(lang)
            except Exception:
                return heuristic_language(text)

        return detect_langid, "langid"
    except Exception:
        pass

    return heuristic_language, "script_heuristic"


def char_count(text: str, pattern: str) -> int:
    return len(re.findall(pattern, text))


def heuristic_language(text: str) -> str:
    stripped = re.sub(r"\s+", "", text or "")
    if not stripped:
        return "unknown"

    hira_kata = char_count(stripped, r"[\u3040-\u30ff]")
    cjk = char_count(stripped, r"[\u3400-\u4dbf\u4e00-\u9fff]")
    hangul = char_count(stripped, r"[\uac00-\ud7af]")
    latin = char_count(stripped, r"[A-Za-z\u00c0-\u024f]")

    total = max(len(stripped), 1)
    if hira_kata / total >= 0.05:
        return "ja"
    if hangul / total >= 0.20:
        return "ko"
    if cjk / total >= 0.20:
        return "zh"
    if latin / total >= 0.50:
        return "latin"
    return "unknown"


def language_matches(predicted: str, target: str) -> bool:
    pred = normalize_lang(predicted)
    tgt = normalize_lang(target)
    if pred == tgt:
        return True
    if pred == "latin" and tgt in LATIN_LANGS:
        return True
    if tgt == "zh" and pred in {"zh-cn", "zh-tw"}:
        return True
    return False


def tokenize(text: str) -> list[str]:
    text = text.strip().lower()
    if not text:
        return []
    spaced = re.sub(r"([\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff])", r" \1 ", text)
    return re.findall(r"\w+|[^\w\s]", spaced, flags=re.UNICODE)


def fallback_corpus_bleu(outputs: list[str], references: list[str]) -> float:
    if not outputs:
        return 0.0

    matches = [0, 0, 0, 0]
    totals = [0, 0, 0, 0]
    hyp_len = 0
    ref_len = 0

    for output, reference in zip(outputs, references):
        hyp = tokenize(output)
        ref = tokenize(reference)
        hyp_len += len(hyp)
        ref_len += len(ref)
        for n in range(1, 5):
            hyp_ngrams = Counter(tuple(hyp[i : i + n]) for i in range(max(len(hyp) - n + 1, 0)))
            ref_ngrams = Counter(tuple(ref[i : i + n]) for i in range(max(len(ref) - n + 1, 0)))
            totals[n - 1] += sum(hyp_ngrams.values())
            matches[n - 1] += sum((hyp_ngrams & ref_ngrams).values())

    if hyp_len == 0:
        return 0.0

    precisions = []
    for match, total in zip(matches, totals):
        if total == 0:
            precisions.append(1.0)
        else:
            precisions.append((match + 1.0) / (total + 1.0))

    brevity = 1.0 if hyp_len > ref_len else math.exp(1.0 - (ref_len / max(hyp_len, 1)))
    bleu = brevity * math.exp(sum(math.log(p) for p in precisions) / 4.0)
    return 100.0 * bleu


def corpus_bleu(outputs: list[str], references: list[str]) -> tuple[float, str]:
    try:
        import sacrebleu  # type: ignore

        return float(sacrebleu.corpus_bleu(outputs, [references]).score), "sacrebleu"
    except Exception:
        return fallback_corpus_bleu(outputs, references), "simple_bleu"


def slug(value: Any) -> str:
    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def experiment_key(value: Any) -> str:
    name = slug(value)
    aliases = {
        "multilingual_generation_control": "main_multilingual_generation",
        "main_multilingual_generation_control": "main_multilingual_generation",
    }
    return aliases.get(name, name)


def run_key(row: dict[str, Any]) -> str:
    if row.get("score_key"):
        return slug(row["score_key"])
    method = slug(row["method"])
    aliases = {
        "language_dims_monolingual": "llama2_7b_ours_monolingual",
        "language_dims_parallel": "llama2_7b_ours_parallel",
    }
    if method in aliases:
        return aliases[method]
    return f"{slug(row['model'])}_{slug(row['method'])}"


def round_float(value: float) -> float:
    return round(float(value), 6)


def optional_number(rows: list[dict[str, Any]], field: str) -> float | int | None:
    values = [row.get(field) for row in rows if row.get(field) is not None]
    if not values:
        return None
    numeric = [float(value) for value in values]
    mean = statistics.mean(numeric)
    return int(mean) if mean.is_integer() else round_float(mean)


def optional_bool(rows: list[dict[str, Any]], field: str) -> bool | None:
    values = [row.get(field) for row in rows if row.get(field) is not None]
    if not values:
        return None
    truthy = {"1", "true", "yes", "y"}
    falsy = {"0", "false", "no", "n"}
    parsed = []
    for value in values:
        if isinstance(value, bool):
            parsed.append(value)
        else:
            text = str(value).strip().lower()
            if text in truthy:
                parsed.append(True)
            elif text in falsy:
                parsed.append(False)
    if not parsed:
        return None
    return all(parsed)


def token_counts(text: Any) -> Counter[str]:
    return Counter(tokenize(str(text)))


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
    output_len = len(tokenize(str(output)))
    reference_len = len(tokenize(str(reference)))
    return abs(math.log((output_len + 1.0) / (reference_len + 1.0)))


def source_copy_rate(output: Any, source: Any) -> float:
    output_tokens = tokenize(str(output))
    if not output_tokens:
        return 0.0
    source_vocab = set(tokenize(str(source)))
    if not source_vocab:
        return 0.0
    copied = sum(1 for token in output_tokens if token in source_vocab)
    return copied / len(output_tokens)


def metric_mean(values: list[float]) -> float:
    return round_float(100.0 * statistics.mean(values)) if values else 0.0


def metric_block(items: list[dict[str, Any]]) -> dict[str, float]:
    successful = [item for item in items if item["_language_correct"]]
    outputs = [str(item["output"]) for item in successful]
    references = [str(item["reference"]) for item in successful]
    bleu, _bleu_impl = corpus_bleu(outputs, references)
    accuracy = statistics.mean(1.0 if item["_language_correct"] else 0.0 for item in items)
    return {
        "acc": round_float(accuracy * 100.0),
        "language_accuracy": round_float(accuracy * 100.0),
        "bleu": round_float(bleu),
        "acc_bleu": round_float(accuracy * bleu),
    }


def evaluate_with_detector(rows: list[dict[str, Any]], detect, detector_name: str) -> dict[str, Any]:
    groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))

    for row in rows:
        row = dict(row)
        row["target_lang"] = normalize_lang(row["target_lang"])
        row["_predicted_lang"] = detect(str(row["output"]))
        row["_language_correct"] = language_matches(row["_predicted_lang"], row["target_lang"])
        row["_language_detector"] = detector_name
        key = run_key(row)
        groups[experiment_key(row["experiment"])][key].append(row)

    experiments: dict[str, Any] = {}
    for experiment in sorted(groups):
        results: dict[str, Any] = {}
        for key in sorted(groups[experiment]):
            items = groups[experiment][key]
            result = metric_block(items)
            by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for item in items:
                by_lang[item["target_lang"]].append(item)
            lang_accs: list[float] = []
            lang_bleus: list[float] = []
            lang_acc_bleus: list[float] = []
            for lang in sorted(by_lang):
                lang_metrics = metric_block(by_lang[lang])
                result[f"{lang}_acc"] = lang_metrics["acc"]
                result[f"{lang}_bleu"] = lang_metrics["bleu"]
                result[f"{lang}_acc_bleu"] = lang_metrics["acc_bleu"]
                lang_accs.append(float(lang_metrics["acc"]))
                lang_bleus.append(float(lang_metrics["bleu"]))
                lang_acc_bleus.append(float(lang_metrics["acc_bleu"]))

            if lang_accs:
                result["macro_language_accuracy"] = round_float(statistics.mean(lang_accs))
            if lang_bleus:
                result["macro_bleu"] = round_float(statistics.mean(lang_bleus))
            if lang_acc_bleus:
                result["macro_acc_bleu"] = round_float(statistics.mean(lang_acc_bleus))
                result["median_lang_acc_bleu"] = round_float(statistics.median(lang_acc_bleus))

            result["reference_token_f1"] = metric_mean(
                [token_f1(item["output"], item["reference"]) for item in items]
            )
            result["length_ratio_error"] = metric_mean(
                [length_ratio_error(item["output"], item["reference"]) for item in items]
            )
            result["source_copy_token_rate"] = metric_mean(
                [source_copy_rate(item["output"], item["source"]) for item in items]
            )

            sentence_count = optional_number(items, "identification_sentence_count")
            dimension_count = optional_number(items, "selected_dimension_count")
            training_free = optional_bool(items, "training_free")
            if sentence_count is not None:
                result["identification_sentence_count"] = sentence_count
            if dimension_count is not None:
                result["selected_dimension_count"] = dimension_count
            if training_free is not None:
                result["training_free"] = 1 if training_free else 0
            results[key] = result
        experiments[experiment] = {"results": results}

    return {"_metadata": {"language_detector": detector_name}, "experiments": experiments}


def evaluate(
    rows: list[dict[str, Any]], fasttext_model: Path | None = None, allow_fallback: bool = False
) -> dict[str, Any]:
    detect, detector_name = build_detector(fasttext_model, allow_fallback)
    return evaluate_with_detector(rows, detect, detector_name)


def write_experiments_md(scores: dict[str, Any], path: Path) -> None:
    lines = [
        "# Experiment Overview",
        "",
        "These experiments evaluate multilingual generation-control artifacts in a method-agnostic way. Each experiment consumes submitted generations and checks whether outputs use the requested language while preserving overlap with the provided references.",
        "",
    ]
    for experiment in sorted(scores.get("experiments", {})):
        if experiment == "identification_efficiency":
            description = "Tests the low-resource setup by recording how many identification examples were used before generation. Lower counts are better when language-control quality remains comparable."
        elif experiment == "sparsity_constraint":
            description = "Tests whether a submission preserves the compact-control constraint by reporting how many internal control resources it uses. Lower counts are better when generation quality remains comparable."
        elif experiment == "training_free_constraint":
            description = "Tests whether a submission keeps the benchmark's no-training condition. This guards against improving language control by fitting new model parameters or an auxiliary controller."
        else:
            description = (
                "Tests whether submitted generations for this benchmark setting satisfy the requested target-language "
                "condition and remain close to the reference outputs. The metrics report target-language accuracy, "
                "corpus BLEU, and their product so systems must balance controllability with generation quality. The "
                "same result row records the constraint side of the claim: identification-data count, reported "
                "control-resource count, and whether the system remains training-free."
            )
        lines.extend(
            [
                f"## {experiment}",
                "",
                description,
                "",
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "-i", required=True, type=Path, help="JSONL generation artifact to evaluate")
    parser.add_argument("--output", "-o", default=Path("scoring/scores.json"), type=Path, help="scores.json output path")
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

    rows = load_jsonl(args.input)
    scores = evaluate(rows, args.fasttext_model, args.allow_language_detector_fallback)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    indent = 2 if args.pretty else None
    args.output.write_text(json.dumps(scores, ensure_ascii=False, indent=indent, sort_keys=True) + "\n", encoding="utf-8")
    write_experiments_md(scores, args.experiments_md)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"evaluate_generation_control.py: error: {exc}", file=sys.stderr)
        raise SystemExit(2)
