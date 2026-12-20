# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-12-20 00:30] - core_claim
- Hardening pass (see `HARDENING.md`). The gym now runs the paper's own setting: Llama-2-7B base, the official prompt and decoding, parallel identification from 50 FLORES-200 dev pairs, K=400, layer 19, α=0.4 at all positions. The hidden test holds the authors' 1,200 test sentences plus 2,400 more (3,600 total). Train is 1,200 disjoint sentences.
- Submissions are `submissions/<name>/steering.json` sparse edit specs. The evaluator owns the model, prompt, decoding, data, language ID and BLEU, enforces the 400-coordinate budget, and gives failed runs 0.
- Final job `ded48d53-6e1`, hidden test:
  - reference 93.58 ACC / 15.29 BLEU / 14.30 ACC×BLEU;
  - no control 11.81 / 18.77 / 2.22;
  - paper Table 2: 92.6 / 17.9 / 16.58.
- Seed sd ≈ 0.13. A better variant scores +0.65 to +0.94 for every seed (paired CI excludes 0). Monolingual, K=50, last-position-only and random dims score below the reference. All REDTEAM shortcuts are inexpressible or fail.

### [2026-05-31 09:50] - core_claim
- CPU validation job `2f0eadc8-854` completed successfully in the container and reran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare`.
- Confirmed the standalone evaluator now emits every nonzero metric used by `scoring/reference.json`, including macro metrics and guardrail metrics.
- Final verification keeps milestone `core_claim`: the packaged Qwen2.5/FLORES reproduction remains a reduced but usable benchmark for the paper's sparse language-control claim.

### [2026-05-31 09:42] - core_claim
- Final verification passed `python validate.py --compare` after documentation cleanup.
- Tightened method-agnostic scoring and evaluation documents so from-scratch agents see the problem and scoring rules without solution details.
- Confirmed `scripts/download.sh` URLs resolve, committed code has no `shared/` references, eval does not import from method code, and train/test score method keys match.

### [2026-05-31 09:16] - method_runs
- Continuation audit confirmed the code implements the paper's sparse language-dimension algorithm, but found packaging issues: the runnable benchmark uses a substituted Qwen2.5 checkpoint and reduced FLORES-only evaluation while some docs still described the direct paper-scale Llama2/FLORES-IWSLT-WMT protocol.
- Updated the benchmark docs to distinguish direct paper reproduction from the packaged substituted-checkpoint protocol, and changed authoritative evaluation to require the configured fastText detector instead of silently falling back.
- Submitting a CPU validation job before restoring `core_claim` under the stricter evaluator.

### [2026-05-31 09:18] - core_claim
- CPU validation job `b16f1d08-76b` reran `scripts/evaluate.sh` on the existing core generation artifacts with the stricter fastText detector requirement and exited successfully.
- The job wrote `scoring/scores.json` with `language_detector` metadata set to `fasttext_lid_176_threshold_0.5`, then passed `python validate.py --compare`.
- Restored `core_claim` for the packaged substituted-checkpoint reproduction: the implemented sparse-dimension intervention improves target-language accuracy over the no-control baseline while preserving the fixed 50-sentence, 400-dimension, training-free constraints.

### [2026-05-31 09:10] - core_claim
- Verified the implementation runs the paper's actual sparse language-dimension method end-to-end: corpus hidden-state means, Top-K dimension selection, and inference-time sparse overwrite intervention.
- Final GPU job `0e6e6d7d-991` completed `scripts/reproduce.sh`, reran the method and no-control baseline, evaluated their JSONL outputs, and passed `python validate.py --compare`.
- On the substituted Qwen2.5-1.5B-Instruct checkpoint, the sparse parallel intervention improved target-language accuracy from 12.4% to 56.4% while preserving the 50 identification sentence, 400 selected dimension, and training-free constraints.

## Stop Justification
- Completed at milestone `core_claim`.
