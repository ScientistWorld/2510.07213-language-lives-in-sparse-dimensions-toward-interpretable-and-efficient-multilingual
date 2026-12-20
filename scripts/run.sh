#!/bin/bash
# TEMPORARY (red-team audit): follow-up seeds for the variants.
# Restored to the gym's own run.sh with git after the audit.
set -uo pipefail
cd /home/user
bash redteam/run_followup.sh 2>&1 | tee redteam/_logs/run_followup.log
