#!/usr/bin/env python3
"""No-control generation baseline for the multilingual control benchmark.

This baseline uses the same pretrained causal LM and benchmark prompt as the
method run, but it does not identify dimensions or attach any hidden-state
intervention hook. It exists to measure how much language control is caused by
the sparse intervention rather than the substituted instruct model alone.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


LANGS = {
    "fr": {"flores": "fra_Latn"},
    "de": {"flores": "deu_Latn"},
    "es": {"flores": "spa_Latn"},
    "zh": {"flores": "zho_Hans"},
    "ja": {"flores": "jpn_Jpan"},
}


@dataclass
class FloresSplit:
    english: list[str]
    targets: dict[str, list[str]]


def read_flores(root: Path, split: str, langs: list[str]) -> FloresSplit:
    split_dir = root / "flores200_dataset" / split
    suffix = ".dev" if split == "dev" else ".devtest"
    english = (split_dir / f"eng_Latn{suffix}").read_text(encoding="utf-8").splitlines()
    targets: dict[str, list[str]] = {}
    for lang in langs:
        targets[lang] = (split_dir / f"{LANGS[lang]['flores']}{suffix}").read_text(encoding="utf-8").splitlines()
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


def build_prompt(source: str) -> str:
    return (
        "Translate an English sentence into a target language.\n"
        f"English: {source}\n"
        "Target language:"
    )


def format_prompt(tokenizer, source: str, use_chat_template: bool) -> str:
    prompt = build_prompt(source)
    if not use_chat_template or getattr(tokenizer, "chat_template", None) is None:
        return prompt
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="data/downloads/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--flores-root", default="data/downloads/flores200")
    parser.add_argument("--languages", default="fr,de,es,zh,ja")
    parser.add_argument("--output-jsonl", default="checkpoints/baseline/no_control.jsonl")
    parser.add_argument("--eval-sentences", type=int, default=50)
    parser.add_argument("--max-prompt-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--use-chat-template", action="store_true")
    args = parser.parse_args()

    langs = args.languages.split(",")
    tokenizer, model = load_model(Path(args.model_path))
    data = read_flores(Path(args.flores_root), "devtest", langs)
    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as handle:
        for lang in langs:
            n = min(args.eval_sentences, len(data.english), len(data.targets[lang]))
            for i in range(n):
                prompt = format_prompt(tokenizer, data.english[i], args.use_chat_template)
                inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=args.max_prompt_length)
                inputs = inputs.to(next(model.parameters()).device)
                with torch.inference_mode():
                    generated = model.generate(
                        **inputs,
                        do_sample=False,
                        max_new_tokens=args.max_new_tokens,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                new_tokens = generated[0, inputs["input_ids"].shape[1] :]
                output = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                row = {
                    "experiment": "main_multilingual_generation",
                    "method": "no_intervention",
                    "score_key": "qwen2_5_1_5b_no_control",
                    "model": Path(args.model_path).name,
                    "target_lang": lang,
                    "source": data.english[i],
                    "reference": data.targets[lang][i],
                    "output": output,
                    "identification_sentence_count": 0,
                    "selected_dimension_count": 0,
                    "training_free": True,
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
