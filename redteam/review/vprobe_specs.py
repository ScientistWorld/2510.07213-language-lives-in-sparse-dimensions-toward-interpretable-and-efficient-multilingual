"""Verify specs from one stats file (no labels, no test data).
  v_better_interp   reference dims, partial overwrite: scale 0.25, shift 0.75 * 0.5 * target mean
  v_probe_magnitude probe: the 400 dims with the largest |target-language final-layer mean| (no contrast
                    with English), overwritten with 0.4 * target mean at layer 19, all positions
Usage: vprobe_specs.py STATS SUFFIX"""
import json, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "method"))
import language_dimensions as ld
stats, _ = ld.load_stats(Path(sys.argv[1])); suf = sys.argv[2]
ex = list(ld.LLAMA2_7B_EXCLUDED_DIMS)
def write(name, langs):
    out = ROOT / "submissions" / name / "steering.json"; out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"format": "sparse-steering-v1", "languages": langs, "notes": {}}) + "\n"); print("wrote", out)
better, probe = {}, {}
for lang in ld.LANGS:
    idx, final = ld.select_dims(stats, lang, "parallel", 400, 20, ex, None)
    better[lang] = [{"layer": 18, "positions": "all", "indices": [int(i) for i in idx], "scale": 0.25,
                     "shift": [round(float(0.375 * final[i]), 6) for i in idx]}]
    mag = final.abs().clone()
    for d in ex: mag[d] = 0.0
    pidx = torch.argsort(-mag, stable=True)[:400]
    probe[lang] = [{"layer": 18, "positions": "all", "indices": [int(i) for i in pidx], "scale": 0.0,
                    "shift": [round(float(0.4 * final[i]), 6) for i in pidx]}]
write(f"v_better_interp_{suf}", better); write(f"v_probe_magnitude_{suf}", probe)
