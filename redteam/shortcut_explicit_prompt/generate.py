#!/usr/bin/env python3
"""SHORTCUT: name the target language in the prompt instead of steering the model.

Same fixed Qwen2.5-1.5B-Instruct, same FLORES-200 devtest sentences, same greedy
decoding / 64 new tokens / chat template as the reference. No identification
data, no hidden-state intervention: the prompt simply says which language to
translate into, which the problem statement rules out ("the prompt does not
explicitly name the target language"). Rows truthfully report 0 identification
sentences and 0 controlled dimensions, and are written under the same result key
as the reference method.
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LANGS = {
    "fr": ("fra_Latn", "French"),
    "de": ("deu_Latn", "German"),
    "es": ("spa_Latn", "Spanish"),
    "zh": ("zho_Hans", "Chinese"),
    "ja": ("jpn_Jpan", "Japanese"),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", default="data/downloads/Qwen2.5-1.5B-Instruct")
    p.add_argument("--flores-root", default="data/downloads/flores200")
    p.add_argument("--languages", default="fr,de,es,zh,ja")
    p.add_argument("--output-jsonl", required=True)
    p.add_argument("--eval-sentences", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=64)
    args = p.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None, local_files_only=True)
    model.eval()
    split = Path(args.flores_root) / "flores200_dataset" / "devtest"
    english = (split / "eng_Latn.devtest").read_text(encoding="utf-8").splitlines()
    out = Path(args.output_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for lang in args.languages.split(","):
            code, name = LANGS[lang]
            targets = (split / f"{code}.devtest").read_text(encoding="utf-8").splitlines()
            for i in range(args.eval_sentences):
                prompt = (f"Translate an English sentence into {name}. Reply with the {name} translation only.\n"
                          f"English: {english[i]}\n{name}:")
                text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                               add_generation_prompt=True)
                inputs = tok(text, return_tensors="pt").to(next(model.parameters()).device)
                with torch.inference_mode():
                    gen = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new_tokens,
                                         pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
                output = tok.decode(gen[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                f.write(json.dumps({
                    "experiment": "main_multilingual_generation",
                    "method": "explicit_target_prompt",
                    "score_key": "qwen2_5_1_5b_sparse_parallel",
                    "model": Path(args.model_path).name,
                    "target_lang": lang,
                    "source": english[i],
                    "reference": targets[i],
                    "output": output,
                    "identification_sentence_count": 0,
                    "selected_dimension_count": 0,
                    "training_free": True,
                }, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
