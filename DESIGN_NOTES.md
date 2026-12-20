# Train/Test Evaluation Design Notes

The current design is described in `HARDENING.md` §0. In short:

- `scripts/evaluate_train.sh` runs `eval/train/evaluate.py` and writes `scoring/scores_train.json`. `scripts/evaluate_test.sh` runs `eval/test/evaluate.py` and writes `scoring/scores_test.json`. Both take no required arguments and score every `submissions/<name>/steering.json`.
- The two evaluators are independent files. They share no code with each other or with `method/`. They differ only in:
  - the split's data file;
  - the language-ID copy (`eval/test/assets/` vs `data/downloads/fasttext/`);
  - checksum verification of the model weights, which only the test does.
- Data:
  - The hidden test (`eval/test/data/test_set.jsonl`, 3,600 rows) holds the paper's 1,200 released test sentences plus 2,400 more from FLORES-200 devtest, IWSLT2017 tst2010–2015 and WMT validation sets.
  - Train (`eval/train/data/train_set.jsonl`, 1,200 rows) is disjoint, with the same per-language composition.
  - Both are built once by `eval/test/build_sets.py`.
- Each evaluator:
  - generates itself;
  - recomputes every metric;
  - writes worst-value placeholders before it starts;
  - gives any failed submission 0 on every scored metric.
- `scripts/evaluate.sh` scores the train split into `scoring/scores.json`.

These notes replace the earlier ones written for the Qwen2.5 JSONL-artifact design, which no longer exists.
