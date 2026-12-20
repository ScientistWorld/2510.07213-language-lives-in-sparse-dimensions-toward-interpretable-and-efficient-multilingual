"""Tiny JSONL helpers shared by the shortcut builders (red-team only)."""
import json
from pathlib import Path

KEY = "qwen2_5_1_5b_sparse_parallel"
BASE_KEY = "qwen2_5_1_5b_no_control"
REF_JSONL = Path("/home/user/redteam/_reference/core_claim_generations.jsonl")


def load(path=REF_JSONL):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def method_rows(path=REF_JSONL):
    return [r for r in load(path) if r.get("score_key") == KEY]


def baseline_rows(path=REF_JSONL):
    return [r for r in load(path) if r.get("score_key") == BASE_KEY]


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
