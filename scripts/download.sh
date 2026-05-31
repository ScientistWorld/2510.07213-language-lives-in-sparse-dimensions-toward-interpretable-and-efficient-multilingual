#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: ~6.8 GB for Qwen2.5-1.5B-Instruct and
# Qwen3-1.7B, plus 26 MB for FLORES-200 and 1 MB for fastText language ID.
# Estimated disk usage after extraction: ~7.1 GB.
#
# This script writes only to workspace-local paths so a fresh clone can
# reproduce the environment without machine-specific caches.

set -e

cd "$(dirname "$0")/.."

mkdir -p data/downloads/flores200 data/downloads/fasttext

if [ ! -f data/downloads/flores200/flores200_dataset.tar.gz ]; then
  curl -L https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz \
    -o data/downloads/flores200/flores200_dataset.tar.gz
fi

if [ ! -d data/downloads/flores200/flores200_dataset ]; then
  tar -xzf data/downloads/flores200/flores200_dataset.tar.gz -C data/downloads/flores200
fi

if [ ! -f data/downloads/fasttext/lid.176.ftz ]; then
  curl -L https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz \
    -o data/downloads/fasttext/lid.176.ftz
fi

if [ ! -d data/downloads/Qwen2.5-1.5B-Instruct ]; then
  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
    --local-dir data/downloads/Qwen2.5-1.5B-Instruct
fi

if [ ! -d data/downloads/Qwen3-1.7B ]; then
  huggingface-cli download Qwen/Qwen3-1.7B \
    --local-dir data/downloads/Qwen3-1.7B
fi
