# Train/Test Evaluation Design Notes

## Checks

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The test script now invokes `eval/test/evaluate.py` and writes `scoring/scores_test.json`; the train script invokes `eval/train/evaluate.py` and writes `scoring/scores_train.json`.
- Checked that both slice evaluators read submitted generation JSONL artifacts and do not import from `method/`, so future methods can be scored through the same artifact interface.
- Checked for `scores_train.json` and `scores_test.json` stubs; none are present.
- Ran `bash -n` on both train/test evaluation scripts.
- Grepped for train/test cross-imports and paper-agreement metric names. No cross-imports or paper-fit scoring metrics were found.

## Changes

- Removed the held-out evaluator's dependency on `scoring/scores_train.json`. The previous test evaluator used visible train scores to filter method keys, which made held-out execution depend on a visible artifact and could fail if the final test runner did not also run the train slice first.
- Added artifact-only guardrail metrics to both `eval/train/evaluate.py` and `eval/test/evaluate.py`:
  - `reference_token_f1`, a lexical adequacy check against the reference.
  - `length_ratio_error`, a penalty for empty or padded generations.
  - `source_copy_token_rate`, a penalty for copying the English source into the target output.
- Updated `scoring/reference.json` so every nonzero metric has `higher_is_better`, `coefficient`, and `description`.
- Added the new guardrail metric definitions to `scoring/reference.json` with modest coefficients so they triangulate the headline ACC/BLEU metrics without replacing them.

## Runtime Concerns For The Runner

- I did not run either evaluator in this file-only design pass. The next runner should confirm that the added guardrail keys appear in both `scores_train.json` and `scores_test.json`.
- The train/test split is a deterministic stratified 50/50 split over 500 generation rows. That gives about 50 rows per target language per slice across the current two method rows, which is usable but still small enough that language-level metrics may be noisy.
- `source_copy_token_rate` may penalize legitimate named entities and numbers shared with the source. Its coefficient is intentionally small; the runner should watch for it dominating only if output text is heavily copied.
- The evaluators still rely on the submitted artifact including the same required JSONL fields: `experiment`, `method`, `model`, `target_lang`, `source`, `reference`, and `output`, plus optional constraint fields for the resource metrics.
