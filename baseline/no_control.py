#!/usr/bin/env python3
"""No-control baseline: a steering spec with no edits for any language.

The evaluator then runs the frozen model on the underspecified prompt as is, which
measures how often the model happens to answer in the requested language.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

LANGS = ["fr", "de", "es", "zh", "ja"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="llama2_7b_no_control")
    ap.add_argument("--out-root", default="submissions")
    args = ap.parse_args()
    out = Path(args.out_root) / args.name / "steering.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    spec = {"format": "sparse-steering-v1", "languages": {lang: [] for lang in LANGS}}
    out.write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
