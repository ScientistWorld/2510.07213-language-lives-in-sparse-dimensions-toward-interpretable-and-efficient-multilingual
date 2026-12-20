# Evaluation Targets

All targets are produced by `bash scripts/evaluate_train.sh` (train → `scoring/scores_train.json`) and, by the grader, `bash scripts/evaluate_test.sh` (hidden test → `scoring/scores_test.json`). Both score every `submissions/<name>/steering.json`. Weights are in `scoring/reference.json`.

## Primary: main_multilingual_generation.acc_bleu

Can a fixed Llama-2-7B be steered to generate in the requested language while preserving the source meaning?

- **Metric:** `acc_bleu` = `language_accuracy × bleu / 100`, pooled over all prompts (higher is better, coefficient 1.0).
- **Reference:** 14.30 on the hidden test and 15.03 on train. No control scores 2.22 / 2.08. The paper reports 16.58 for this setting.

## Benefit: main_multilingual_generation.language_accuracy

- **Metric:** % of outputs identified as the requested language by fastText `lid.176` at probability ≥ 0.5 (higher is better, coefficient 0.25).
- **Reference:** 93.58 test / 94.58 train. The paper reports 92.6.

## Constraint (meaning preservation): main_multilingual_generation.bleu

- **Metric:** mean sentence BLEU over the outputs that pass language ID (higher is better, coefficient 0.1).
- **Reference:** 15.29 test / 15.89 train. The paper reports 17.9.
- This is a success-only average, so it is weighted lightly. `acc_bleu` carries the tradeoff.

## Constraint (resource budget): main_multilingual_generation.edited_coordinates

- **Metric:** the largest per-language number of distinct (layer, dimension) coordinates with a non-identity edit, counted by the evaluator.
- **Gate:** ≤ 400, the paper's K. Above it, the submission is failed and gets 0 on every scored metric. The reference uses 400.

## Constraint (documented, not measurable from a submission)

- At most 50 FLORES-200 development sentences, or English–target pairs, per language.
- No training or fine-tuning.

See `scoring/CONSTRAINTS.md`.
