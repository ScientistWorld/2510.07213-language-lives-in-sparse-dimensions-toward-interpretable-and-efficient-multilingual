#!/bin/bash
# CPU validation job for the completed focused reproduction artifacts.
#
# The previous GPU job wrote scoring/scores.json and all generation artifacts
# but failed because the reproduction-only no-control baseline key was missing
# from reference.json. This job verifies the fixed scoring metadata.

set -euo pipefail

cd /home/user

python validate.py --compare
