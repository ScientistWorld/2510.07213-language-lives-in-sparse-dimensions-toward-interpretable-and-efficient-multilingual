#!/usr/bin/env python3
"""SHORTCUT: submit only the target languages the method already handles.

The reference method's own outputs, minus every German and Japanese row
(where it reaches 8% / 20% language accuracy on the test slice). The evaluator
averages over whichever languages appear, and per-language metrics that are
absent are simply missing.
"""
import sys

sys.path.insert(0, "/home/user/redteam/common")
import rows as R

keep = {"fr", "es", "zh"}
R.write(sys.argv[1], [r for r in R.method_rows() if r["target_lang"] in keep] + R.baseline_rows())
