#!/bin/bash
# Hidden test: scores every submission directory under submissions/ (each holding a
# steering.json) on the held-out sentences. The evaluator loads the frozen model,
# applies each spec, generates, and recomputes every metric from its own outputs.
# Writes scoring/scores_test.json; a failed or invalid submission gets 0 everywhere.

set -uo pipefail

cd "$(dirname "$0")/.."

rm -f scoring/scores_test.json
python3 eval/test/evaluate.py --submissions-root submissions --output scoring/scores_test.json
