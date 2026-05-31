# Verification Report

## Initial Assessment

The workspace started at milestone `core_claim`. The claimed milestone is justified: the method code implements the paper's sparse language-dimension computation, the generated artifacts come from method and baseline runs, evaluation reads those artifacts rather than rerunning the method, and prior GPU/CPU jobs had already demonstrated the core effect.

## Issues Found

- **Minor:** The standalone `scripts/evaluate.sh` output omitted several nonzero metrics listed in `scoring/reference.json`; train/test scoring already had these, but the main `scores.json` needed the same macro and guardrail quantities.
- **Minor:** `acc` duplicated `language_accuracy` while carrying a nonzero coefficient, which would double-count the same benefit metric.
- **Cosmetic:** Stale throwaway files under `tmp/` were removed. Unrelated system-tracked root files and trajectory deletions were left untouched.

## Fixes Applied

- Updated `eval/evaluate_generation_control.py` so the main evaluator writes macro language accuracy, macro BLEU, macro ACC*BLEU, median per-language ACC*BLEU, reference-token F1, length-ratio error, and source-copy rate into `scoring/scores.json`.
- Set the duplicate `acc` metric coefficient to `0.0` in `scoring/reference.json` and documented it as an alias of `language_accuracy`, preserving it for paper-table comparability without affecting the gym score twice.
- Ran CPU validation job `2f0eadc8-854`; it completed successfully and reran `scripts/evaluate.sh`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `python validate.py --compare` inside the container. The validation log reports all scoring and structure checks passed, including method/eval separation, no committed `shared/` references, train/test independence, matching train/test method keys, and primary-metric discrimination.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can use the reproduced method and artifacts, and from-scratch agents can use the problem, data, and evaluator without depending on the paper implementation. The scoring rubric now rewards the scientific quantities directly rather than reproduction fidelity, and the latest container validation passed end to end.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: the packaged benchmark uses an open Qwen2.5-1.5B-Instruct checkpoint and reduced FLORES-only evaluation because the paper's original checkpoints are gated.
