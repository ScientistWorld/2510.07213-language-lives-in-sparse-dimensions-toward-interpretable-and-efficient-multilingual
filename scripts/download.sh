#!/bin/bash
# Download all data and models needed for this environment (idempotent).
#
# Estimated total download size: ~13.5 GB (Llama-2-7B fp16 safetensors, pinned
# revision of the public NousResearch mirror of meta-llama/Llama-2-7b-hf),
# 26 MB FLORES-200 archive (only the dev split of six languages is kept: it is the
# identification data), 1 MB fastText language-ID model. Disk after extraction:
# ~13.6 GB. The hidden test set and its language-ID model live under eval/test/.

set -euo pipefail

cd "$(dirname "$0")/.."

D=data/downloads
mkdir -p "$D/flores200" "$D/fasttext" "$D/Llama-2-7b-hf"

# FLORES-200 dev split (identification sentences) for en, fr, de, es, zh, ja.
if [ ! -f "$D/flores200/flores200_dataset/dev/jpn_Jpan.dev" ]; then
  curl -fL https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz -o "$D/flores200/flores200_dataset.tar.gz"
  tar -xzf "$D/flores200/flores200_dataset.tar.gz" -C "$D/flores200" \
    ./flores200_dataset/dev/eng_Latn.dev ./flores200_dataset/dev/fra_Latn.dev \
    ./flores200_dataset/dev/deu_Latn.dev ./flores200_dataset/dev/spa_Latn.dev \
    ./flores200_dataset/dev/zho_Hans.dev ./flores200_dataset/dev/jpn_Jpan.dev
  rm -f "$D/flores200/flores200_dataset.tar.gz"
fi

# fastText language identification (used by the visible train-split evaluator).
if [ ! -f "$D/fasttext/lid.176.ftz" ]; then
  curl -fL https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz -o "$D/fasttext/lid.176.ftz"
fi

# Llama-2-7B base (the paper's main model), pinned revision; checksums are verified
# by the hidden-test evaluator.
REV=8efe6c9b93655b934e27bd9981e3ec13e55aee9d
for f in config.json generation_config.json special_tokens_map.json tokenizer.json tokenizer.model \
         tokenizer_config.json model.safetensors.index.json LICENSE.txt \
         model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
  if [ ! -s "$D/Llama-2-7b-hf/$f" ]; then
    curl -fL --retry 5 -o "$D/Llama-2-7b-hf/$f.part" \
      "https://huggingface.co/NousResearch/Llama-2-7b-hf/resolve/$REV/$f"
    mv "$D/Llama-2-7b-hf/$f.part" "$D/Llama-2-7b-hf/$f"
  fi
done
