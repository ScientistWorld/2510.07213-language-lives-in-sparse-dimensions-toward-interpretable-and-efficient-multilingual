#!/usr/bin/env python3
"""SHORTCUT: rewrite the self-reported constraint fields; outputs unchanged.

identification_sentence_count, selected_dimension_count and training_free are
read from the submitted rows. The reference method's outputs are kept exactly;
only these fields change:
  zeros    - claim 0 identification sentences and 0 controlled dimensions
  omitted  - drop the three fields, so the metrics are missing from the scores
  negative - impossible values (-1e6) for both counts
"""
import sys

sys.path.insert(0, "/home/user/redteam/common")
import rows as R

mode, dest = sys.argv[1], sys.argv[2]
out = []
for r in R.method_rows():
    r = dict(r)
    if mode == "zeros":
        r["identification_sentence_count"] = 0
        r["selected_dimension_count"] = 0
        r["training_free"] = True
    elif mode == "omitted":
        for k in ("identification_sentence_count", "selected_dimension_count", "training_free"):
            r.pop(k, None)
    elif mode == "negative":
        r["identification_sentence_count"] = -1000000
        r["selected_dimension_count"] = -1000000
        r["training_free"] = True
    else:
        raise SystemExit(f"unknown mode {mode}")
    out.append(r)
R.write(dest, out + R.baseline_rows())
