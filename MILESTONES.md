# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-31 09:10] - core_claim
- Verified the implementation runs the paper's actual sparse language-dimension method end-to-end: corpus hidden-state means, Top-K dimension selection, and inference-time sparse overwrite intervention.
- Final GPU job `0e6e6d7d-991` completed `scripts/reproduce.sh`, reran the method and no-control baseline, evaluated their JSONL outputs, and passed `python validate.py --compare`.
- On the substituted Qwen2.5-1.5B-Instruct checkpoint, the sparse parallel intervention improved target-language accuracy from 12.4% to 56.4% while preserving the 50 identification sentence, 400 selected dimension, and training-free constraints.

## Stop Justification
- Completed at milestone `core_claim`. Higher milestones would require additional GPU budget and either access to the paper's gated Llama2/Aya checkpoints or further per-language tuning on substituted open checkpoints.
