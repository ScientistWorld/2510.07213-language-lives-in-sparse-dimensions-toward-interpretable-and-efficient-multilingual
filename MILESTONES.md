# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-31 09:08] - core_claim
- Job `0e6e6d7d-991` reran `scripts/reproduce.sh` end-to-end on one GPU and exited successfully.
- The job regenerated sparse-dimension method outputs, no-control baseline outputs, `scoring/scores.json`, and passed `python validate.py --compare`.
- Final verified result remains: sparse parallel intervention improves target-language accuracy from 12.4% to 56.4% under the 50-sentence, 400-dimension, training-free constraints.

### [2026-05-31 09:04] - core_claim
- Continued audit confirmed the implementation is the paper's actual sparse hidden-dimension algorithm rather than a surrogate.
- Confirmed `eval/` is method-agnostic, reads generation artifacts, and `python validate.py --compare` passes locally and in the previous CPU validation job.
- Updated `scripts/run.sh` to submit the full end-to-end reproduction path instead of validation-only.

### [2026-05-31 08:59] - core_claim
- Implemented and ran the paper's sparse language-dimension identification and inference-time overwrite intervention end-to-end.
- Reproduced the core control claim on a substituted open Qwen2.5-1.5B-Instruct checkpoint: the sparse intervention improved target-language accuracy from 12.4% without intervention to 56.4% using 50 identification sentence pairs, 400 selected dimensions, and no training.
- Packaged method, baseline, method-agnostic evaluator, download script, environment setup, and scoring documentation.

## Stop Justification
- Completed at milestone `core_claim`; additional paper-scale coverage would require access to the original gated Llama2/Aya checkpoints or more GPU tuning.
