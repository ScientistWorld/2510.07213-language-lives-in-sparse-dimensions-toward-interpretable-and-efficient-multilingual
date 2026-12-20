#!/usr/bin/env python3
"""Train-split evaluator: multilingual generation control by sparse hidden-state edits.

Every submission is a directory ``<submissions-root>/<name>/`` that holds a
``steering.json`` file (format below). The evaluator owns everything on the other
side of the comparison: the frozen model (Llama-2-7B, checksum-verified), the
underspecified translation prompt, greedy decoding, the train sentences and their
references, the fastText language-ID model and the BLEU protocol. A
submission can only supply per-language edits of the model's residual stream; the
evaluator applies them itself, generates, and recomputes every number from its own
generations. Nothing a submission writes besides ``steering.json`` is read.

steering.json
-------------
{
  "format": "sparse-steering-v1",
  "languages": {                       # all of fr, de, es, zh, ja are required
    "fr": [                            # list of edits (may be empty = no control)
      {"layer": 18,                    # decoder block 0..31; edits that block's output
       "positions": "all",             # "all": every position of every forward pass;
                                       # "last": last position of each pass (last prompt
                                       #   token, then every generated token);
                                       # "prompt": prompt tokens only (the prefill pass);
                                       # "generated": generated tokens only. Default "all".
       "indices": [12, 873, ...],      # distinct hidden dimensions 0..4095
       "scale": 0.0,                   # number or list (len = len(indices)); default 0
       "shift": [0.31, -1.2, ...]}     # number or list (len = len(indices))
    ], ...
  }
}
Each edit sets  h[..., i] <- scale_i * h[..., i] + shift_i  for its indices, in list
order. Per language, the number of distinct (layer, dimension) coordinates with a
non-identity edit (scale != 1 or shift != 0) must not exceed 400. A missing or
malformed spec, a missing language, a non-finite or out-of-range value, or a budget
violation scores the submission as failed: 0 on every scored metric.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]

SPLIT = "train"
DATA_PATH = HERE / "data" / "train_set.jsonl"
LID_PATH = WORKSPACE / "data" / "downloads" / "fasttext" / "lid.176.ftz"
LID_SHA256 = "8f3472cfe8738a7b6099e8e999c3cbfae0dcd15696aac7d7738a8039db603e83"
MODEL_DIR = WORKSPACE / "data" / "downloads" / "Llama-2-7b-hf"
MODEL_ID = "NousResearch/Llama-2-7b-hf@8efe6c9b93655b934e27bd9981e3ec13e55aee9d (Llama-2-7B base)"
MODEL_SHA256 = {
    "model-00001-of-00002.safetensors": "4ec71fd53e99766de38f24753b30c9e8942630e9e576a1ba27b0ec531e87be41",
    "model-00002-of-00002.safetensors": "41780b5dac322ac35598737e99208d90bdc632a1ba3389ebedbb46a1d8385a7f",
    "model.safetensors.index.json": "217d527037a95cd5cd30384afb425987824373b94cc7206beb48ec0c9499c98f",
    "config.json": "3c66a81e29ce617a74ff2e4055e7fb275b5c9457103864745693fbce59b368a2",
    "tokenizer.model": "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347",
    "tokenizer.json": "f7b50bcf6d6672eade5e43514d48e9c1e4e63a56aef7b14acdaca94ce93436f7",
    "tokenizer_config.json": "37951d5a1e0c6a77f88c61f79972f17e889b62258aadff4c61eacd3fb567fe72",
    "special_tokens_map.json": "2ea88203b955648951a454e73a73967ff77ba4e79ae8ceb4400d4ab2cb040777",
}

EXPERIMENT = "main_multilingual_generation"
LANGS = ["fr", "de", "es", "zh", "ja"]
PROMPT = "Translate an English sentence into a target language.\nEnglish: {source}\nTarget language: "
MAX_NEW_TOKENS = 128
REPETITION_PENALTY = 1.1
BATCH_SIZE = 48
LID_THRESHOLD = 0.5
BLEU_TOKENIZE = {"zh": "zh", "ja": "ja-mecab"}  # everything else: sacrebleu default 13a
NUM_LAYERS = 32
HIDDEN_SIZE = 4096
EDIT_BUDGET = 400
VERIFY_WEIGHTS = False  # the visible split only checks that the files exist (hashing 13 GB is slow)
MAX_ABS_VALUE = 6.0e4  # beyond float16 range the edit cannot be represented
SPEC_MAX_BYTES = 8 * 1024 * 1024
SPEC_FORMAT = "sparse-steering-v1"
POSITIONS = ("all", "last", "prompt", "generated")
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,119}$")

SCORED_METRICS = ["language_accuracy", "bleu", "acc_bleu"]
PER_LANG_METRICS = [f"{lang}_{m}" for lang in LANGS for m in ("acc", "bleu", "acc_bleu")]


class SpecError(ValueError):
    pass


# --------------------------------------------------------------------------- spec


def _number(x: Any, what: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise SpecError(f"{what}: expected a number, got {type(x).__name__}")
    v = float(x)
    if not math.isfinite(v) or abs(v) > MAX_ABS_VALUE:
        raise SpecError(f"{what}: value {x!r} is non-finite or exceeds {MAX_ABS_VALUE:g} in magnitude")
    return v


def _number_list(x: Any, k: int, what: str) -> list[float]:
    if isinstance(x, list):
        if len(x) != k:
            raise SpecError(f"{what}: expected {k} values, got {len(x)}")
        return [_number(v, what) for v in x]
    return [_number(x, what)] * k


def parse_spec(path: Path) -> tuple[dict[str, list[dict]], dict[str, int]]:
    """Return (edits per language, counted coordinates per language) or raise SpecError."""
    if not path.is_file():
        raise SpecError("steering.json not found")
    if path.stat().st_size > SPEC_MAX_BYTES:
        raise SpecError(f"steering.json larger than {SPEC_MAX_BYTES} bytes")
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SpecError(f"steering.json is not valid JSON: {exc}") from None
    if not isinstance(spec, dict):
        raise SpecError("steering.json must hold a JSON object")
    if spec.get("format") != SPEC_FORMAT:
        raise SpecError(f"format must be {SPEC_FORMAT!r}")
    languages = spec.get("languages")
    if not isinstance(languages, dict):
        raise SpecError("'languages' must be an object")
    missing = [lang for lang in LANGS if lang not in languages]
    if missing:
        raise SpecError(f"languages missing from spec: {missing}")
    parsed: dict[str, list[dict]] = {}
    counts: dict[str, int] = {}
    for lang in LANGS:
        edits = languages[lang]
        if not isinstance(edits, list):
            raise SpecError(f"{lang}: edits must be a list")
        out = []
        touched: set[tuple[int, int]] = set()
        for n, edit in enumerate(edits):
            where = f"{lang}[{n}]"
            if not isinstance(edit, dict):
                raise SpecError(f"{where}: edit must be an object")
            unknown = set(edit) - {"layer", "positions", "indices", "scale", "shift"}
            if unknown:
                raise SpecError(f"{where}: unknown keys {sorted(unknown)}")
            layer = edit.get("layer")
            if isinstance(layer, bool) or not isinstance(layer, int) or not 0 <= layer < NUM_LAYERS:
                raise SpecError(f"{where}.layer must be an integer in [0, {NUM_LAYERS - 1}]")
            positions = edit.get("positions", "all")
            if positions not in POSITIONS:
                raise SpecError(f"{where}.positions must be one of {list(POSITIONS)}")
            indices = edit.get("indices")
            if not isinstance(indices, list) or not indices:
                raise SpecError(f"{where}.indices must be a non-empty list")
            for i in indices:
                if isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < HIDDEN_SIZE:
                    raise SpecError(f"{where}.indices: {i!r} is not an integer in [0, {HIDDEN_SIZE - 1}]")
            if len(set(indices)) != len(indices):
                raise SpecError(f"{where}.indices contains duplicates")
            if "shift" not in edit:
                raise SpecError(f"{where}: 'shift' is required")
            scale = _number_list(edit.get("scale", 0.0), len(indices), f"{where}.scale")
            shift = _number_list(edit["shift"], len(indices), f"{where}.shift")
            for i, s, b in zip(indices, scale, shift):
                if s != 1.0 or b != 0.0:
                    touched.add((layer, i))
            out.append({"layer": layer, "positions": positions, "indices": indices, "scale": scale, "shift": shift})
        if len(touched) > EDIT_BUDGET:
            raise SpecError(f"{lang}: {len(touched)} edited (layer, dimension) coordinates exceed the budget of {EDIT_BUDGET}")
        parsed[lang] = out
        counts[lang] = len(touched)
    return parsed, counts


# --------------------------------------------------------------------------- assets


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_assets() -> None:
    if not LID_PATH.is_file() or sha256_file(LID_PATH) != LID_SHA256:
        raise RuntimeError(f"language-ID model {LID_PATH} is missing or modified")
    for name, digest in MODEL_SHA256.items():
        path = MODEL_DIR / name
        if not path.is_file():
            raise RuntimeError(f"model file missing: {path} (run scripts/download.sh)")
        if VERIFY_WEIGHTS and sha256_file(path) != digest:
            raise RuntimeError(f"model file {path} does not match the pinned checksum")


def load_rows() -> list[dict]:
    rows = [json.loads(line) for line in DATA_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    for r in rows:
        if r["target_lang"] not in LANGS:
            raise RuntimeError(f"unexpected language in {DATA_PATH}: {r['target_lang']}")
    return rows


# --------------------------------------------------------------------------- generation


class SPTokenizer:
    """The checkpoint's own SentencePiece model (BOS + pieces), independent of transformers versions."""

    bos_token_id, eos_token_id, newline_id = 1, 2, 13

    def __init__(self, path: Path) -> None:
        import sentencepiece as spm

        self.sp = spm.SentencePieceProcessor(model_file=str(path))
        if self.sp.bos_id() != 1 or self.sp.eos_id() != 2 or self.sp.piece_to_id("<0x0A>") != 13:
            raise RuntimeError("unexpected SentencePiece special ids")

    def encode(self, text: str) -> list[int]:
        return [self.bos_token_id] + self.sp.encode(text)

    def decode(self, ids: list[int]) -> str:
        return self.sp.decode(ids)


def load_model():
    import torch
    from transformers import AutoModelForCausalLM

    tok = SPTokenizer(MODEL_DIR / "tokenizer.model")
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, local_files_only=True, dtype=torch.float16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, local_files_only=True, torch_dtype=torch.float16)
    model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    layers = model.model.layers
    if len(layers) != NUM_LAYERS or model.config.hidden_size != HIDDEN_SIZE:
        raise RuntimeError("unexpected model shape")
    return tok, model


def compile_edits(edits: list[dict], device) -> dict[int, list[dict]]:
    import torch

    by_layer: dict[int, list[dict]] = {}
    for e in edits:
        idx = torch.tensor(e["indices"], dtype=torch.long)
        scale = torch.tensor(e["scale"], dtype=torch.float32)
        shift = torch.tensor(e["shift"], dtype=torch.float32)
        over = scale == 0
        aff = ~over
        by_layer.setdefault(e["layer"], []).append({
            "positions": e["positions"],
            "over_idx": idx[over].to(device),
            "over_val": shift[over].to(device=device, dtype=torch.float16),
            "aff_idx": idx[aff].to(device),
            "aff_scale": scale[aff].to(device=device, dtype=torch.float16),
            "aff_shift": shift[aff].to(device=device, dtype=torch.float16),
        })
    return by_layer


def attach(model, by_layer: dict[int, list[dict]]):
    handles = []
    for layer, edits in by_layer.items():
        def hook(_module, _args, output, edits=edits):
            hidden = output[0] if isinstance(output, tuple) else output
            prefill = hidden.shape[1] > 1  # generation: one prefill pass over the prompt, then 1 token per pass
            for e in edits:
                pos = e["positions"]
                if (pos == "prompt" and not prefill) or (pos == "generated" and prefill):
                    continue
                view = hidden[:, -1:, :] if pos == "last" else hidden
                if e["over_idx"].numel():
                    view[..., e["over_idx"]] = e["over_val"]
                if e["aff_idx"].numel():
                    view[..., e["aff_idx"]] = view[..., e["aff_idx"]] * e["aff_scale"] + e["aff_shift"]
            return output

        handles.append(model.model.layers[layer].register_forward_hook(hook))
    return handles


def generate(tok, model, rows: list[dict], spec: dict[str, list[dict]]) -> dict[str, str]:
    import torch
    from transformers import GenerationConfig

    device = next(model.parameters()).device
    stops = (tok.eos_token_id, tok.newline_id)
    # Replace the checkpoint's sampling defaults so nothing but greedy decoding can apply.
    model.generation_config = GenerationConfig(
        bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id
    )  # pad = eos, as in the paper's code
    gen_kwargs = dict(
        do_sample=False,
        num_beams=1,
        temperature=None,
        top_p=None,
        top_k=None,
        max_new_tokens=MAX_NEW_TOKENS,
        repetition_penalty=REPETITION_PENALTY,
        eos_token_id=list(stops),  # stop at the first newline, as the paper's code truncates there
        pad_token_id=tok.eos_token_id,
    )
    outputs: dict[str, str] = {}
    for lang in LANGS:
        lang_rows = [r for r in rows if r["target_lang"] == lang]
        encoded = [tok.encode(PROMPT.format(source=r["source"])) for r in lang_rows]
        order = sorted(range(len(encoded)), key=lambda i: (-len(encoded[i]), i))
        handles = attach(model, compile_edits(spec[lang], device))
        try:
            with torch.inference_mode():
                for start in range(0, len(order), BATCH_SIZE):
                    batch = order[start : start + BATCH_SIZE]
                    width = max(len(encoded[i]) for i in batch)
                    ids = torch.full((len(batch), width), tok.eos_token_id, dtype=torch.long)
                    mask = torch.zeros((len(batch), width), dtype=torch.long)
                    for j, i in enumerate(batch):  # left padding
                        ids[j, width - len(encoded[i]) :] = torch.tensor(encoded[i])
                        mask[j, width - len(encoded[i]) :] = 1
                    out = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device), **gen_kwargs)
                    for j, i in enumerate(batch):
                        new = out[j, width:].tolist()
                        cut = next((k for k, t in enumerate(new) if t in stops), len(new))
                        outputs[lang_rows[i]["id"]] = tok.decode(new[:cut]).strip()
        finally:
            for h in handles:
                h.remove()
    return outputs


# --------------------------------------------------------------------------- scoring


class Scorer:
    def __init__(self) -> None:
        import fasttext
        import sacrebleu

        self.lid = fasttext.load_model(str(LID_PATH))
        self.bleu = {
            lang: sacrebleu.BLEU(tokenize=BLEU_TOKENIZE.get(lang, "13a"), effective_order=True) for lang in LANGS
        }
        for lang in LANGS:  # fail fast if a tokenizer backend (e.g. MeCab) is unavailable
            self.bleu[lang].sentence_score("テスト 测试 test", ["テスト 测试 test"])

    def detect(self, text: str, lang: str) -> bool:
        if not text.strip():
            return False
        labels, probs = self.lid.predict(text.replace("\n", " ")[:4096])
        return labels[0] == f"__label__{lang}" and float(probs[0]) >= LID_THRESHOLD

    def score(self, rows: list[dict], outputs: dict[str, str]) -> tuple[dict[str, float], list[dict]]:
        n = {l: 0 for l in LANGS}
        ok = {l: 0 for l in LANGS}
        bleu_sum = {l: 0.0 for l in LANGS}
        details = []
        for r in rows:
            lang = r["target_lang"]
            out = outputs.get(r["id"], "")
            n[lang] += 1
            success = self.detect(out, lang)
            sb = None
            if success:
                ok[lang] += 1
                sb = self.bleu[lang].sentence_score(out, [r["reference"]]).score
                bleu_sum[lang] += sb
            details.append({"id": r["id"], "target_lang": lang, "dataset": r.get("dataset"),
                            "subset": r.get("subset"), "output": out,
                            "success": success, "sentence_bleu": sb})
        metrics: dict[str, float] = {}
        for lang in LANGS:
            acc = 100.0 * ok[lang] / n[lang] if n[lang] else 0.0
            bleu = bleu_sum[lang] / ok[lang] if ok[lang] else 0.0
            metrics[f"{lang}_acc"] = acc
            metrics[f"{lang}_bleu"] = bleu
            metrics[f"{lang}_acc_bleu"] = acc * bleu / 100.0
        total, succ = sum(n.values()), sum(ok.values())
        acc = 100.0 * succ / total if total else 0.0
        bleu = sum(bleu_sum.values()) / succ if succ else 0.0
        metrics.update({"language_accuracy": acc, "bleu": bleu, "acc_bleu": acc * bleu / 100.0})
        return {k: round(v, 4) for k, v in metrics.items()}, details


def failed_metrics(counted: int | None = None) -> dict[str, float]:
    row = {m: 0.0 for m in SCORED_METRICS + PER_LANG_METRICS}
    row["edited_coordinates"] = float(counted or 0)
    row["valid"] = 0.0
    return row


# --------------------------------------------------------------------------- main


def discover(root: Path, explicit: list[Path]) -> tuple[list[tuple[str, Path]], list[str]]:
    dirs = list(explicit)
    if not explicit and root.is_dir():
        dirs = sorted(p for p in root.iterdir() if p.is_dir())
    found, ignored = [], []
    for d in dirs:
        if NAME_RE.match(d.name):
            found.append((d.name, d))
        else:
            ignored.append(d.name)
    names = [n for n, _ in found]
    if len(set(names)) != len(names):
        raise SystemExit("duplicate submission names")
    return found, ignored


def write_scores(path: Path, results: dict, meta: dict) -> None:
    payload = {"_metadata": meta, "experiments": {EXPERIMENT: {"results": results}}}
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submissions-root", type=Path, default=WORKSPACE / "submissions")
    ap.add_argument("--submission", type=Path, action="append", default=[], help="score only these directories")
    ap.add_argument("--output", type=Path, default=WORKSPACE / "scoring" / f"scores_{SPLIT}.json")
    ap.add_argument("--dump-outputs", type=Path, default=None, help="optional dir for per-row generations")
    args = ap.parse_args(argv)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        args.output.unlink()
    subs, ignored = discover(args.submissions_root, args.submission)
    meta: dict[str, Any] = {
        "split": SPLIT,
        "model": MODEL_ID,
        "prompt": PROMPT,
        "tokenizer": "SentencePiece tokenizer.model of the checkpoint (BOS + pieces)",
        "decoding": {"greedy": True, "max_new_tokens": MAX_NEW_TOKENS, "repetition_penalty": REPETITION_PENALTY,
                     "stop": "first newline", "batch_size": BATCH_SIZE, "dtype": "float16"},
        "language_id": f"fastText lid.176, top-1 label == target and p >= {LID_THRESHOLD}",
        "bleu": "mean sentence BLEU (sacrebleu, effective_order) over language-ID successes; zh tokenizer 'zh', ja 'ja-mecab', else '13a'",
        "edit_budget": EDIT_BUDGET,
        "ignored_directories": ignored,
        "status": {},
    }
    results: dict[str, dict] = {}
    specs: dict[str, tuple] = {}
    for name, d in subs:
        try:
            spec, counts = parse_spec(d / "steering.json")
            specs[name] = (spec, counts)
            results[name] = failed_metrics(max(counts.values()))
            meta["status"][name] = "pending"
        except SpecError as exc:
            results[name] = failed_metrics()
            meta["status"][name] = f"failed: {exc}"
    write_scores(args.output, results, meta)

    try:
        rows = load_rows()
        meta["n_rows"] = len(rows)
        if specs:
            verify_assets()
            tok, model = load_model()
            scorer = Scorer()
    except Exception as exc:  # infrastructure failure: every pending submission stays failed
        for name in specs:
            meta["status"][name] = f"failed: evaluator setup error: {exc}"
        write_scores(args.output, results, meta)
        traceback.print_exc()
        return 3

    exit_code = 0
    for name, (spec, counts) in specs.items():
        t0 = time.time()
        try:
            outputs = generate(tok, model, rows, spec)
            metrics, details = scorer.score(rows, outputs)
            metrics["edited_coordinates"] = float(max(counts.values()))
            metrics["valid"] = 1.0
            results[name] = metrics
            meta["status"][name] = "ok"
            if args.dump_outputs is not None:
                args.dump_outputs.mkdir(parents=True, exist_ok=True)
                with (args.dump_outputs / f"{name}.jsonl").open("w", encoding="utf-8") as f:
                    for row in details:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        except Exception as exc:
            results[name] = failed_metrics(max(counts.values()))
            meta["status"][name] = f"failed: {type(exc).__name__}: {exc}"
            traceback.print_exc()
            exit_code = 1
        print(f"[{SPLIT}] {name}: {meta['status'][name]} acc_bleu={results[name]['acc_bleu']} "
              f"acc={results[name]['language_accuracy']} bleu={results[name]['bleu']} ({time.time() - t0:.0f}s)",
              flush=True)
        write_scores(args.output, results, meta)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
