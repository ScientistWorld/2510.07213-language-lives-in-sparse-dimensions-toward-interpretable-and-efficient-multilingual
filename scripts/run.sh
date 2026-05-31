#!/bin/bash
# Final end-to-end reproduction job for the core multilingual generation
# control claim. This reruns the paper's sparse-dimension intervention and the
# no-control baseline, combines their JSONL artifacts, evaluates them, and
# validates the packaged scores.

set -euo pipefail

cd /home/user

bash scripts/reproduce.sh
