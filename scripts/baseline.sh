#!/bin/bash
# No-control baseline: an empty steering spec (the frozen model on the underspecified prompt).
#
# Usage: bash scripts/baseline.sh   -> submissions/llama2_7b_no_control/steering.json

set -euo pipefail

cd "$(dirname "$0")/.."

python3 baseline/no_control.py --name llama2_7b_no_control --out-root submissions
