#!/usr/bin/env python3
"""[red-team weaker variant] Copy of method/language_dimensions.py with RANDOM dimensions.

Training-free language-specific dimension identification and steering.

This implements the paper's actual computation:
1. Average hidden states for a small multilingual corpus.
2. Select Top-K dimensions with largest language-specific differences.
3. During generation, overwrite only those dimensions at one layer with
   alpha-scaled target-language corpus means.
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


LANGS = {
    "fr": {"flores": "fra_Latn", "name": "French"},
    "de": {"flores": "deu_Latn", "name": "German"},
    "es": {"flores": "spa_Latn", "name": "Spanish"},
    "zh": {"flores": "zho_Hans", "name": "Chinese"},
    "ja": {"flores": "jpn_Jpan", "name": "Japanese"},
}


@dataclass
class FloresSplit:
    english: list[str]
    targets: dict[str, list[str]]


def read_flores(root: Path, split: str, langs: list[str]) -> FloresSplit:
    split_dir = root / "flores200_dataset" / split
    english_path = split_dir / "eng_Latn.dev" if split == "dev" else split_dir / "eng_Latn.devtest"
    suffix = ".dev" if split == "dev" else ".devtest"
    english = english_path.read_text(encoding="utf-8").splitlines()
    targets: dict[str, list[str]] = {}
    for lang in langs:
        code = LANGS[lang]["flores"]
        path = split_dir / f"{code}{suffix}"
        targets[lang] = path.read_text(encoding="utf-8").splitlines()
    return FloresSplit(english=english, targets=targets)


def load_model(model_path: Path):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        local_files_only=True,
        trust_remote_code=True,
    )
    model.eval()
    return tokenizer, model


def sentence_mean(
    model,
    tokenizer,
    text: str,
    layer_index: int,
    max_length: int,
) -> torch.Tensor:
    device = next(model.parameters()).device
    batch = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to(device)
    with torch.inference_mode():
        outputs = model(**batch, output_hidden_states=True, use_cache=False)
    hidden = outputs.hidden_states[layer_index].float().squeeze(0)
    mask = batch["attention_mask"].squeeze(0).bool()
    return hidden[mask].mean(dim=0).cpu()


def corpus_mean(
    model,
    tokenizer,
    sentences: list[str],
    layer_index: int,
    max_length: int,
) -> torch.Tensor:
    means = [sentence_mean(model, tokenizer, text, layer_index, max_length) for text in sentences]
    return torch.stack(means, dim=0).mean(dim=0)


def identify(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    langs = args.languages.split(",")
    tokenizer, model = load_model(Path(args.model_path))
    data = read_flores(Path(args.flores_root), "dev", langs)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for lang in langs:
        n = min(args.identification_sentences, len(data.english), len(data.targets[lang]))
        indices = random.sample(range(len(data.english)), n)
        target = [data.targets[lang][i] for i in indices]
        target_final = corpus_mean(model, tokenizer, target, args.final_layer, args.max_length)
        if args.mode == "parallel":
            english = [data.english[i] for i in indices]
            reference = corpus_mean(model, tokenizer, english, args.final_layer, args.max_length)
        elif args.mode == "monolingual":
            reference = corpus_mean(model, tokenizer, target, args.anchor_layer, args.max_length)
        else:
            raise ValueError(f"unknown mode: {args.mode}")

        diff = (target_final - reference).abs()
        # ABLATION (key idea removed): K random dimensions instead of the top-K
        # largest |mean difference| dimensions. Values written are still the
        # target-language final-layer means at those indices.
        generator = torch.Generator().manual_seed(args.seed * 100 + langs.index(lang))
        topk = torch.randperm(diff.numel(), generator=generator)[: min(args.top_k, diff.numel())].cpu()
        artifact = {
            "language": lang,
            "mode": args.mode,
            "indices": topk,
            "target_final_mean": target_final,
            "target_selected_mean": target_final[topk].cpu(),
            "diff": diff.cpu(),
            "model_path": str(args.model_path),
            "anchor_layer": args.anchor_layer,
            "final_layer": args.final_layer,
            "top_k": int(topk.numel()),
            "identification_sentences": n,
            "seed": args.seed,
        }
        torch.save(artifact, out_dir / f"{args.mode}_{lang}.pt")


def build_prompt(source: str) -> str:
    return (
        "Translate an English sentence into a target language.\n"
        f"English: {source}\n"
        "Target language:"
    )


def format_generation_prompt(tokenizer, source: str, use_chat_template: bool) -> str:
    prompt = build_prompt(source)
    if not use_chat_template:
        return prompt
    if getattr(tokenizer, "chat_template", None) is None:
        return prompt
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def attach_intervention(
    model,
    layer: int,
    indices: torch.Tensor,
    values: torch.Tensor,
    alpha: float,
    position: str,
):
    block = model.model.layers[layer]
    indices = indices.to(dtype=torch.long)
    if values.numel() != indices.numel():
        values = values[indices]

    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            hidden = output[0].clone()
            rest = output[1:]
        else:
            hidden = output.clone()
            rest = None
        local_indices = indices.to(device=hidden.device)
        local_values = values.to(device=hidden.device, dtype=hidden.dtype) * alpha
        if position == "all":
            hidden[..., local_indices] = local_values
        elif position == "last":
            if hidden.dim() == 3:
                hidden[:, -1, local_indices] = local_values
            elif hidden.dim() == 2:
                hidden[-1, local_indices] = local_values
            else:
                raise ValueError(f"unsupported hidden shape for last-position intervention: {tuple(hidden.shape)}")
        else:
            raise ValueError(f"unknown intervention position: {position}")
        if rest is None:
            return hidden
        return (hidden, *rest)

    return block.register_forward_hook(hook)


def generate(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    langs = args.languages.split(",")
    tokenizer, model = load_model(Path(args.model_path))
    data = read_flores(Path(args.flores_root), "devtest", langs)
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    eos = tokenizer.eos_token_id

    with out_path.open("w", encoding="utf-8") as f:
        for lang in langs:
            artifact = torch.load(Path(args.artifact_dir) / f"{args.mode}_{lang}.pt", map_location="cpu")
            n = min(args.eval_sentences, len(data.english), len(data.targets[lang]))
            for i in range(n):
                prompt = format_generation_prompt(tokenizer, data.english[i], args.use_chat_template)
                inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=args.max_prompt_length)
                inputs = inputs.to(next(model.parameters()).device)
                handle = attach_intervention(
                    model,
                    args.intervention_layer,
                    artifact["indices"],
                    artifact.get("target_selected_mean", artifact["target_final_mean"]),
                    args.alpha,
                    args.intervention_position,
                )
                try:
                    with torch.inference_mode():
                        generated = model.generate(
                            **inputs,
                            do_sample=False,
                            max_new_tokens=args.max_new_tokens,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=eos,
                        )
                finally:
                    handle.remove()
                new_tokens = generated[0, inputs["input_ids"].shape[1] :]
                output = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                row = {
                    "experiment": "main_multilingual_generation",
                    "method": f"language_dims_{args.mode}",
                    "score_key": args.score_key or f"llama2_7b_ours_{args.mode}",
                    "model": Path(args.model_path).name,
                    "target_lang": lang,
                    "source": data.english[i],
                    "reference": data.targets[lang][i],
                    "output": output,
                    "identification_sentence_count": artifact["identification_sentences"],
                    "selected_dimension_count": artifact["top_k"],
                    "training_free": True,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model-path", default="data/downloads/Qwen2.5-1.5B-Instruct")
    common.add_argument("--flores-root", default="data/downloads/flores200")
    common.add_argument("--languages", default="fr,de,es,zh,ja")
    common.add_argument("--mode", choices=["monolingual", "parallel"], default="monolingual")
    common.add_argument("--seed", type=int, default=13)

    p_identify = sub.add_parser("identify", parents=[common])
    p_identify.add_argument("--output-dir", default="checkpoints/language_dimensions")
    p_identify.add_argument("--identification-sentences", type=int, default=50)
    p_identify.add_argument("--top-k", type=int, default=200)
    p_identify.add_argument("--anchor-layer", type=int, default=20)
    p_identify.add_argument("--final-layer", type=int, default=-1)
    p_identify.add_argument("--max-length", type=int, default=192)
    p_identify.set_defaults(func=identify)

    p_generate = sub.add_parser("generate", parents=[common])
    p_generate.add_argument("--artifact-dir", default="checkpoints/language_dimensions")
    p_generate.add_argument("--output-jsonl", default="checkpoints/language_dimensions/predictions.jsonl")
    p_generate.add_argument("--eval-sentences", type=int, default=20)
    p_generate.add_argument("--intervention-layer", type=int, default=19)
    p_generate.add_argument("--alpha", type=float, default=0.4)
    p_generate.add_argument("--intervention-position", choices=["last", "all"], default="last")
    p_generate.add_argument("--use-chat-template", action="store_true")
    p_generate.add_argument("--score-key")
    p_generate.add_argument("--max-prompt-length", type=int, default=512)
    p_generate.add_argument("--max-new-tokens", type=int, default=96)
    p_generate.set_defaults(func=generate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
