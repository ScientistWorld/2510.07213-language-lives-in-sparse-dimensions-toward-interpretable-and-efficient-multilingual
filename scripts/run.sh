#!/bin/bash
# Post-audit CPU validation for the core multilingual generation-control
# benchmark. This reruns the method-agnostic evaluator on the already generated
# artifacts with the stricter fastText language-detector requirement, then
# validates the packaged scores.

set -euo pipefail

cd /home/user

test -f checkpoints/core_claim_generations.jsonl
test -f data/downloads/fasttext/lid.176.ftz

bash scripts/evaluate.sh checkpoints/core_claim_generations.jsonl scoring/scores.json
python validate.py --compare
