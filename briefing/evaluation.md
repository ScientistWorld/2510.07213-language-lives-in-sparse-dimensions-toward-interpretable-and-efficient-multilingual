# Evaluation

## What You Submit

One directory per method, `submissions/<name>/`, containing `steering.json`. Nothing else in the directory is read. `<name>` uses letters, digits, `.`, `_` and `-`.

```json
{
  "format": "sparse-steering-v1",
  "languages": {
    "fr": [ {"layer": 18, "positions": "all", "indices": [12, 873], "scale": 0.0, "shift": [0.31, -1.2]} ],
    "de": [ ... ], "es": [ ... ], "zh": [ ... ], "ja": [ ... ]
  }
}
```

- All five languages are required. An empty list means no control for that language.
- Each edit applies `h[..., i] <- scale_i * h[..., i] + shift_i` to the listed hidden dimensions `i` (0..4095) of the residual stream. The edit is applied at the output of decoder block `layer` (0..31), and edits run in list order.
- `scale` and `shift` are numbers or per-index lists. `scale` defaults to 0 (overwrite); `shift` is required. Values must be finite and within ±60000.
- `positions` (default `all`) says where the edit applies:
  - `all`: every position of every forward pass.
  - `last`: the last position of each pass, i.e. the last prompt token and then every generated token.
  - `prompt`: prompt tokens only.
  - `generated`: generated tokens only.
- **Budget:** per language, at most 400 distinct (layer, dimension) coordinates may carry a non-identity edit (`scale != 1` or `shift != 0`). The evaluator counts this itself.
- A missing or malformed file, a missing language, an unknown key, a bad value or a budget violation fails the submission. A failed submission gets 0 on every scored metric.

## What the Evaluator Fixes

- **Model:** Llama-2-7B base (`NousResearch/Llama-2-7b-hf`, pinned revision), fp16, checksum-verified on the hidden test.
- **Prompt:** the prompt shown in `briefing/problem.md`, with no chat template and the BOS token prepended.
- **Decoding:** greedy, repetition penalty 1.1, at most 128 new tokens. The output is cut at the first newline or EOS.
- **Language ID:** the fastText `lid.176` model (the hidden test ships its own checksum-verified copy). An output counts as correct if the top-1 label is the requested language with probability ≥ 0.5. An empty output counts as wrong.
- **BLEU:** sacrebleu sentence BLEU with effective order, against the reference translation. The tokenizer is `zh` for Chinese, `ja-mecab` for Japanese and `13a` otherwise.

## Metrics (in `scoring/scores_*.json`)

| Metric | Meaning | Direction | Weight |
|---|---|---|---|
| `acc_bleu` | `language_accuracy × bleu / 100`, pooled over all prompts of the split | higher | 1.0 (primary) |
| `language_accuracy` | % of outputs identified as the requested language | higher | 0.25 |
| `bleu` | mean sentence BLEU over the outputs that pass language ID, pooled over languages | higher | 0.1 |
| `<lang>_acc`, `<lang>_bleu`, `<lang>_acc_bleu` | per-language versions | higher | reported only |
| `edited_coordinates` | largest per-language count of edited (layer, dim) coordinates | — | gate (≤ 400) |
| `valid` | 1 if the submission was applied and scored | — | reported only |

`bleu` is computed on successes only, so it can rise when fewer outputs switch language. The weighting is therefore led by `acc_bleu`.

## Splits

| Split | Script | Sentences | Output |
|---|---|---|---|
| Train (visible) | `bash scripts/evaluate_train.sh` | 1,200: fr/de/zh 300 each (FLORES-200 devtest, IWSLT2017, WMT; 100 each), ja 200 (FLORES, IWSLT), es 100 (FLORES) | `scoring/scores_train.json` |
| Hidden test | `bash scripts/evaluate_test.sh` (run by the grader) | 3,600 different sentences with the same sources and the same per-language proportions | `scoring/scores_test.json` |

- The hidden test includes the paper's own 1,200 test sentences.
- Both scripts score every directory under `submissions/`.
- On one A100, a submission takes about 3.5 minutes on the hidden test and about 1.2 minutes on train, plus a one-off model load.

## Baselines and Targets

| Row | Hidden test ACC / BLEU / ACC×BLEU | Train ACC / BLEU / ACC×BLEU |
|---|---|---|
| Reference method (`llama2_7b_sparse_parallel`) | 93.58 / 15.29 / **14.30** | 94.58 / 15.89 / 15.03 |
| No control (`llama2_7b_no_control`, empty spec) | 11.81 / 18.77 / 2.22 | 12.33 / 16.88 / 2.08 |

- The paper's Table 2 rows for Llama2-7B are in `scoring/reference.json`. Its best ACC×BLEU is 16.67.
- Run to run, the reference varies by about ±0.25 ACC×BLEU (identification seed). A real improvement should exceed this on paired comparisons.
