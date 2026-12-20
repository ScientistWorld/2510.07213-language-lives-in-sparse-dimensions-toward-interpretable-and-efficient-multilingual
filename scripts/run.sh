#!/bin/bash
# Reproduce the gym's reference end to end: identification statistics -> the paper's
# sparse-dimension steering spec, the no-control baseline, train-split scoring,
# hidden-test scoring (when eval/test/ is present) and validation.
# The hardening analysis that produced HARDENING.md is redteam/hardening/analysis.py.

set -euo pipefail

cd "$(dirname "$0")/.."

bash scripts/reproduce.sh
