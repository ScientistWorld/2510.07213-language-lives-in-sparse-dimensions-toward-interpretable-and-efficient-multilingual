#!/bin/bash
# TEMPORARY (red-team audit): run every red-team variant and shortcut.
# Restored to the gym's own run.sh with git after the audit.
set -uo pipefail
cd /home/user
bash redteam/run_all.sh 2>&1 | tee redteam/_logs/run_all.log
