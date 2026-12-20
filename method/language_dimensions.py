#!/usr/bin/env python3
"""Language-specific dimensions (Zhong et al., 2025): identification + sparse overwrite spec.

Follows the authors' release (github.com/ku-nlp/language-specific-dimensions):

extract
    Llama-2-7B is run as an encoder on N sentences sampled from the FLORES-200 dev
    split (``random.seed(seed); random.sample(range(997), N)``; the same indices for
    every language). For every sentence the token-averaged representation is taken
    at every depth and averaged over sentences, giving per-language corpus means.
    Depth keys follow the release: ``layer_0`` is the embedding output, ``layer_k``
    (1 <= k <= 30) is the output of decoder block k-1, and ``layer_31`` (the "final
    layer") is the last block's residual stream before its MLP (the input of
    ``layers[31].post_attention_layernorm``).

build
    parallel:     diff = mean_en[final]   - mean_lang[final]
    monolingual:  diff = mean_lang[anchor] - mean_lang[final]
    Dimensions 1415 and 2533 (Llama-2-7B's massive-activation dimensions) are
    excluded, as in the release. The top-K dimensions by |diff| are overwritten at
    the output of decoder block ``layer - 1`` (paper layer numbers are 1-based) with
    ``alpha * mean_lang[final]`` at every position (prompt and generated tokens).
    The result is written as ``<out-root>/<name>/steering.json`` in the
    ``sparse-steering-v1`` format that the evaluators apply.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

LANGS = ["fr", "de", "es", "zh", "ja"]
FLORES = {"en": "eng_Latn", "fr": "fra_Latn", "de": "deu_Latn", "es": "spa_Latn", "zh": "zho_Hans", "ja": "jpn_Jpan"}
NUM_LAYERS = 32
HIDDEN = 4096
LLAMA2_7B_EXCLUDED_DIMS = (1415, 2533)


# --------------------------------------------------------------------------- extract


def read_flores_dev(root: Path) -> dict[str, list[str]]:
    out = {}
    for lang, code in FLORES.items():
        path = root / "flores200_dataset" / "dev" / f"{code}.dev"
        out[lang] = path.read_text(encoding="utf-8").splitlines()
    n = {len(v) for v in out.values()}
    if len(n) != 1:
        raise RuntimeError(f"FLORES dev files have different lengths: {n}")
    return out


def extract(args: argparse.Namespace) -> None:
    import sentencepiece as spm
    import torch
    from transformers import AutoModelForCausalLM

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    data = read_flores_dev(Path(args.flores_root))
    n_dev = len(data["en"])
    if args.num_samples > n_dev:
        raise ValueError(f"num_samples {args.num_samples} > {n_dev}")
    indices = random.sample(range(n_dev), args.num_samples)

    # The checkpoint's own SentencePiece model (BOS + pieces), as the authors' Llama-2 tokenizer encodes.
    sp = spm.SentencePieceProcessor(model_file=str(Path(args.model_path) / "tokenizer.model"))
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True, dtype=torch.bfloat16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True, torch_dtype=torch.bfloat16)
    model.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    device = next(model.parameters()).device
    layers = model.model.layers
    assert len(layers) == NUM_LAYERS

    captured: dict[int, torch.Tensor] = {}

    def save(key):
        def hook(_m, _inp, out):
            captured[key] = (out[0] if isinstance(out, tuple) else out).detach()
        return hook

    handles = [model.model.embed_tokens.register_forward_hook(save(0))]
    for k in range(1, NUM_LAYERS - 1):  # layer_k = output of block k-1, k = 1..30
        handles.append(layers[k - 1].register_forward_hook(save(k)))

    def pre_mlp(_m, inp, _out):
        captured[NUM_LAYERS - 1] = inp[0].detach()

    handles.append(layers[NUM_LAYERS - 1].post_attention_layernorm.register_forward_hook(pre_mlp))

    means = {}
    try:
        with torch.inference_mode():
            for lang in FLORES:
                acc = torch.zeros(NUM_LAYERS, HIDDEN, dtype=torch.float64)
                for i in indices:
                    ids = ([1] + sp.encode(data[lang][i]))[: args.max_length]
                    captured.clear()
                    model(input_ids=torch.tensor([ids], device=device), use_cache=False)
                    for k in range(NUM_LAYERS):
                        acc[k] += captured[k][0].float().mean(dim=0).double().cpu()
                means[lang] = (acc / len(indices)).float()
                print(f"extracted {lang} over {len(indices)} sentences", flush=True)
    finally:
        for h in handles:
            h.remove()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"means": means, "indices": indices, "seed": args.seed, "num_samples": args.num_samples,
                "split": "FLORES-200 dev", "model_path": str(args.model_path)}, out)
    print(f"saved {out}")


# --------------------------------------------------------------------------- build


def load_stats(path: Path):
    """Means per language: tensor [32, 4096]. Accepts this module's .pt or the release's JSON."""
    import torch

    if path.suffix == ".json":
        summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
        return {lang: torch.tensor([summary[lang][f"layer_{k}"]["mean"] for k in range(NUM_LAYERS)], dtype=torch.float32)
                for lang in FLORES}, None
    obj = torch.load(path, map_location="cpu", weights_only=True)
    return obj["means"], obj


def select_dims(stats, lang: str, setting: str, k: int, anchor: int, excluded, random_seed: int | None):
    import torch

    final = stats[lang][NUM_LAYERS - 1]
    if random_seed is not None:
        pool = [d for d in range(HIDDEN) if d not in set(excluded)]
        rng = random.Random(f"{random_seed}-{lang}")
        return torch.tensor(sorted(rng.sample(pool, k)), dtype=torch.long), final
    if setting == "parallel":
        source = stats["en"][NUM_LAYERS - 1]
    elif setting == "monolingual":
        source = stats[lang][anchor]
    else:
        raise ValueError(setting)
    diff = (source - final).abs()
    for d in excluded:
        diff[d] = 0.0
    idx = torch.argsort(-diff, stable=True)[:k]
    return idx, final


def build(args: argparse.Namespace) -> None:
    stats, _ = load_stats(Path(args.stats))
    overrides = json.loads(args.per_lang) if args.per_lang else {}
    excluded = [] if args.no_exclude else list(LLAMA2_7B_EXCLUDED_DIMS)
    spec = {"format": "sparse-steering-v1", "languages": {}, "notes": {}}
    for lang in LANGS:
        layer, alpha = overrides.get(lang, (args.layer, args.alpha))
        idx, final = select_dims(stats, lang, args.setting, args.k, args.anchor_layer, excluded, args.random_dims_seed)
        values = (alpha * final[idx]).tolist()
        spec["languages"][lang] = [{
            "layer": int(layer) - 1,
            "positions": args.positions,
            "indices": [int(i) for i in idx.tolist()],
            "scale": 0.0,
            "shift": [round(float(v), 6) for v in values],
        }] if args.k > 0 else []
        spec["notes"][lang] = {"paper_layer_1based": int(layer), "alpha": float(alpha)}
    spec["notes"]["method"] = {
        "setting": args.setting, "k": args.k, "anchor_layer": args.anchor_layer, "positions": args.positions,
        "random_dims_seed": args.random_dims_seed, "stats": str(args.stats),
    }
    out = Path(args.out_root) / args.name / "steering.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec) + "\n", encoding="utf-8")
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("--model-path", default="data/downloads/Llama-2-7b-hf")
    e.add_argument("--flores-root", default="data/downloads/flores200")
    e.add_argument("--seed", type=int, default=42)
    e.add_argument("--num-samples", type=int, default=50)
    e.add_argument("--max-length", type=int, default=512)
    e.add_argument("--output", required=True)
    e.set_defaults(func=extract)
    b = sub.add_parser("build")
    b.add_argument("--stats", required=True)
    b.add_argument("--setting", choices=["parallel", "monolingual"], default="parallel")
    b.add_argument("--k", type=int, default=400)
    b.add_argument("--layer", type=int, default=19, help="1-based intervention layer (paper numbering)")
    b.add_argument("--alpha", type=float, default=0.4)
    b.add_argument("--anchor-layer", type=int, default=20, help="monolingual anchor depth key (layer_k)")
    b.add_argument("--positions", choices=["all", "last"], default="all")
    b.add_argument("--per-lang", default="", help='JSON {"fr": [layer, alpha], ...} overriding --layer/--alpha')
    b.add_argument("--random-dims-seed", type=int, default=None, help="ablation: random instead of top-K dims")
    b.add_argument("--no-exclude", action="store_true", help="do not exclude dims 1415/2533")
    b.add_argument("--name", required=True)
    b.add_argument("--out-root", default="submissions")
    b.set_defaults(func=build)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
