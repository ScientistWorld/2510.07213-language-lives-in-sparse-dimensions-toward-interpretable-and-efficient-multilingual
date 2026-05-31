#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export TOKENIZERS_PARALLELISM=false
export LANGUAGES="${LANGUAGES:-fr,de,es,zh,ja}"
export IDENTIFICATION_SENTENCES="${IDENTIFICATION_SENTENCES:-50}"
export EVAL_SENTENCES="${EVAL_SENTENCES:-20}"
export TOP_K="${TOP_K:-200}"
export ALPHA="${ALPHA:-0.4}"
export INTERVENTION_LAYER="${INTERVENTION_LAYER:-19}"

bash scripts/method.sh monolingual
