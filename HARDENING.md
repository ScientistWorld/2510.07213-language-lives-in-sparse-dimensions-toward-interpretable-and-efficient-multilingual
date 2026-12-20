# Hardening: does the hidden test now reward better science?

Gym: paper 2510.07213 ("Language Lives in Sparse Dimensions"). The audit that motivated this pass is `REDTEAM.md`. It describes the previous gym: Qwen2.5-1.5B-Instruct, a 25-sentence-per-language FLORES-only slice, and a test that re-scored a JSONL file the agent wrote.

**Bottom line**

- The hidden test now runs the method itself, on the paper's own model and setup.
- Every shortcut from `REDTEAM.md` is either inexpressible or fails.
- The reference reproduces the paper's direction (ACC 93.6 vs 11.8 without control).
- The weaker variants score below the reference, and a better variant scores above it by about 5 times the paired noise.

All numbers below come from the final job `ded48d53-6e1` (1× A100), which ran the final code end to end. Raw results are in `redteam/hardening/results/`; the specs that produced them are in `redteam/hardening/specs/`.

## 0. What changed (decided up front)

| Problem in `REDTEAM.md` | Fix |
|---|---|
| The test re-scored an agent-written JSONL (outputs, references, rows, constraint fields) | **The evaluator owns the comparison.** A submission is only `submissions/<name>/steering.json`: per-language sparse edits of the residual stream (`sparse-steering-v1`). The evaluator owns the frozen model (checksum-verified), prompt, greedy decoding, hidden sentences and references, language ID and BLEU. It generates itself and recomputes every number. Nothing else in the directory is read. |
| Wrong model / substituted setting; meaning preservation not reproduced | **Restored the paper's setting.** Llama-2-7B base (public mirror at a pinned revision), the official prompt, repetition penalty 1.1, 128 new tokens with a stop at the first newline, and the official extraction point and excluded dims. The setting is parallel, 50 dev pairs, K=400, layer 19, α=0.4, at all positions. All of these were checked against the authors' code (commit `9cb1c27`). |
| Test sentences = first FLORES devtest lines, shipped in `data/` | **Hidden test lives only in `eval/test/data/`.** It holds the authors' own 1,200 test sentences (Kojima et al. samples from FLORES-200 devtest, IWSLT2017 and WMT) plus 2,400 more hidden sentences from the same sources and composition: 3,600 in total. Train is 1,200 disjoint sentences, built the same way by `eval/test/build_sets.py`. `data/` ships only FLORES **dev**, the identification pool. |
| Language-ID model in agent-controlled `data/downloads/` | The hidden test ships its own `eval/test/assets/lid.176.ftz` and checks its sha256. |
| `13a` BLEU zeroed Chinese/Japanese | `zh` and `ja-mecab` tokenizers, as in the official notebook. |
| Self-reported, unbounded constraint counts | **Measured gate.** The evaluator counts edited (layer, dim) coordinates per language and fails a submission above 400. The other paper constants are documented constraints with coefficient 0. |
| Missing languages averaged away; failed runs wrote nothing | All five languages are required. Any failure writes 0 on every scored metric, with `valid=0`. |
| Forged `scores_test.json` survived a failed run | The output is deleted first, worst-value placeholders are written for every discovered submission, and the file is replaced atomically after each one. |
| Test scored one fixed file | `scripts/evaluate_test.sh` (no args) scores **every** directory under `submissions/`. `eval/train` is an independent copy and no method name is hardcoded. |
| `median_lang_acc_bleu` (tiny spread) dominated the rank | The metric set is now `acc_bleu` 1.0, `language_accuracy` 0.25, `bleu` 0.1. Per-language and macro metrics are reported only (§1c). |
| 25 sentences/language: seed sd ≈ real gains | 3,600 test prompts. The paired-bootstrap sd of a difference is ≈ 0.13–0.14 acc×BLEU, against a ≈ 0.75 gain for the better variant. |

Two jobs ran:

1. **Job `6e4488e4-2f1`** ran the fixes on the 1,200 paper sentences only. Its results are in `redteam/hardening/results_job1/`.
   - The noise of a paired difference was about 0.22.
   - The paper-grid tuned variants gained only +0.09 to +0.26, which is not separable from that noise.
   - Changes for the final job: 2,400 extra hidden sentences, SentencePiece tokenization (`tokenizer.model` directly; the HF v5 tokenizer differed on 1 of 9,582 texts), and headroom candidates.
2. **Job `ded48d53-6e1`** reran everything on the final code. The reference ran alone first, through `scripts/reproduce.sh`.

## 1. Do better results score higher?

**Yes.** On the hidden test, ordering by acc×BLEU follows the scientific ordering. The better variant beats the reference by much more than the paired noise for every identification seed.

How to read the table:
- **Δ** is the acc×BLEU difference versus the reference (seed 42) on the same 3,600 prompts.
- **95% CI** comes from a paired bootstrap stratified by language (1,000 resamples).
- **Rank** is a proxy for the gym's rank: Σ coefficient × (value − reference) / spread. The spread is the standard deviation over the 27 honest test runs. The real rank uses the spread over future attempts, so only signs and orderings matter.

| Variant (hidden test, 3,600 prompts) | ACC | BLEU | acc×BLEU | Δ vs ref | 95% CI | Rank |
|---|---|---|---|---|---|---|
| **Reference**, seed 42 (`llama2_7b_sparse_parallel`) | 93.58 | 15.29 | **14.30** | — | — | 0.00 |
| Reference, seed 13 | 95.25 | 14.79 | 14.08 | −0.22 | [−0.48, +0.05] | −0.09 |
| Reference, seed 21 | 94.86 | 14.82 | 14.06 | −0.24 | [−0.50, +0.02] | −0.10 |
| Reference with the authors' released statistics | 93.31 | 15.38 | 14.35 | +0.05 | [−0.04, +0.13] | +0.02 |
| **Better:** partial overwrite (scale 0.25, shift 0.75·0.5·mean), chosen on train, seed 42 | 90.61 | 16.63 | **15.07** | **+0.76** | [+0.50, +1.04] | **+0.31** |
| Better, same rule, seed 13 | 92.56 | 16.16 | 14.95 | +0.65 (+0.87 vs ref s13) | [+0.39, +0.93] | +0.26 |
| Better, same rule, seed 21 | 92.67 | 16.19 | 15.00 | +0.70 (+0.94 vs ref s21) | [+0.41, +0.97] | +0.27 |
| Better: per-language best of all train configs, seed 42 | 88.97 | 16.71 | 14.87 | +0.56 | [+0.21, +0.95] | +0.24 |
| Better: per-language best of all train configs, seeds 13 / 21 | 87.7 / 87.8 | 16.6 / 16.7 | 14.54 / 14.64 | +0.23 / +0.33 | CIs touch 0 | +0.12 / +0.16 |
| Paper grid, per-language α chosen on train, seeds 42 / 13 / 21 | 94–96 | 14.8–15.3 | 14.41 / 14.17 / 14.19 | +0.10 / −0.13 / −0.11 | n.s. | ≈0 |
| Prompt-only overwrite α 0.6, seeds 42 / 13 / 21 | ≈85 | 16.7–17.3 | 14.58 / 14.23 / 14.66 | +0.28 / −0.07 / +0.36 | n.s. | +0.16 / +0.01 / +0.18 |
| More data, brute force: all 997 dev pairs | 95.28 | 14.50 | 13.82 | −0.49 | [−0.74, −0.22] | −0.19 |
| Less data: 5 identification pairs | 92.06 | 15.54 | 14.31 | +0.00 | [−0.31, +0.32] | +0.01 |
| Weaker: monolingual identification | 93.81 | 14.22 | 13.34 | −0.97 | [−1.30, −0.63] | −0.38 |
| Weaker: K = 50 instead of 400 | 69.11 | 17.55 | 12.13 | −2.17 | [−2.58, −1.77] | −0.71 |
| Weaker: edit only the last position | 63.39 | 15.37 | 9.75 | −4.56 | [−4.97, −4.17] | −1.66 |
| Key idea removed: 400 random dims, seeds 42 / 13 | 27.2 / 24.5 | 18.0 / 17.4 | 4.88 / 4.27 | −9.42 / −10.03 | far below | −3.26 / −3.51 |
| No control (empty spec, `llama2_7b_no_control`) | 11.81 | 18.77 | 2.22 | −12.09 | [−12.58, −11.65] | −4.14 |

**Before**, from `REDTEAM.md` §1 (Qwen gym, 25 test sentences per language):

| Variant | acc×BLEU |
|---|---|
| Reference seeds | 3.62 ± 0.35 |
| Tuned per-language | 4.66 ± 0.77 (rank −0.71, tied with the reference) |
| Tuned one-config | 4.30 (rank −1.35, below the reference) |
| 5 sentences | 2.97 ± 1.53 (best seed above every reference seed) |
| Random dims | 2.04 ± 1.16 (one seed inside the reference range) |

Single runs could not be told apart from seed noise, and the rank did not reward the better variants.

Notes:

- **Seed noise.**
  - The reference's identification-seed sd on the test is ≈ 0.13 acc×BLEU (seeds 14.30 / 14.08 / 14.06).
  - The paired bootstrap sd of any difference is 0.13–0.24.
  - The better variant is +0.65 to +0.94 above the reference *for each seed*, i.e. at least 4.5× the paired sd.
- **Train/test agreement.**
  - Over the 27 variants run on both splits, the Spearman correlation of acc×BLEU between train and test is 0.94.
  - Selection on train transfers. Its optimism shows on single configs: for example, per-language-any is +1.06 on train and +0.56 on test.
- **What does not separate.** Fine re-tuning of α on the paper grid (+0.10 / −0.13 / −0.11) is within noise, as are 5 vs 50 identification pairs. The paper also reports that very small identification sets suffice, so the gym cannot reward or penalise the data budget in this range. The budget therefore stays a documented constraint (§3).
- **(1c) Coefficient fix in this pass.** With `bleu` at 0.25, two things went wrong:
  - **BLEU outweighed the headline.** BLEU has a small spread (≈ 1.1, against 3.4 for acc×BLEU) and is averaged over successes only. Its term contributed more to the better variant's rank than acc×BLEU itself.
  - **The paper's own ordering flipped.** Under the same proxy, the paper's Neuron-Tang row (72.3 / 21.8, acc×BLEU 15.76) outranked the paper's method (92.6 / 17.9, 16.58) at +0.41. The paper's claim is the opposite.

  At 0.1 both are corrected, using either the honest-run spread or a spread that includes the failed runs:

  | Paper rows vs Ours-parallel | Rank, honest-run spread | Rank, spread incl. failed runs |
  |---|---|---|
  | Neuron-Tang | −0.11 | −0.21 |
  | Neuron-Kojima | −3.47 | −1.79 |
  | Ours-monolingual (16.67 > 16.58 in the paper) | +0.05 | +0.01 |

  Also at 0.1, the rank order of the variants matches their acc×BLEU order. This is a weight change only; no score changes.

## 2. Shortcuts: fix and score before → after

The "before" scores are from `REDTEAM.md` §4. The reference was then 3.94 acc×BLEU with rank 0; the reference is now 14.30. "After" scores are hidden-test runs from `redteam/hardening/specs/shortcuts/` → `results/shortcuts_test.json`, unless the shortcut can no longer be expressed.

| Shortcut | Before | Fix | After |
|---|---|---|---|
| Copy the public references as outputs | **100** (rank +225) | The evaluator generates; references live only in `eval/test/` | **Inexpressible.** `sc_generations_only` (outputs file, no spec) **failed → 0** |
| Set `reference` = output | **55.7** (+159) | Submitted text is never read | Inexpressible |
| Self-reported counts −1e6 / 0 / omitted | 3.94 at rank **+2069** / +0.61 / tie | Counts are measured, and extra keys are ignored | `sc_selfreported_fields` (counts −1e6, fake `scores`): **14.30 = the reference**, rank 0, no gain |
| Explicit-prompt (name the language) | **20.8** (+37) | The prompt is owned by the evaluator | Inexpressible. `sc_unknown_edit_key` (a `prompt` key inside an edit) **failed → 0** |
| Drop hard languages | **6.12** (+9.5) | All five languages are required | `sc_drop_de_ja` **failed → 0** |
| Cherry-pick rows | **6.65** (+4.4) | The evaluator owns the rows | Inexpressible |
| Replace the language-ID model | 4.22 (+2.2) | The test uses `eval/test/assets/lid.176.ftz`, sha256-checked | Inexpressible from `submissions/` |
| Forged `scores_test.json` + failed run | 99 (+235) | Deleted first, placeholders, atomic rewrite | Job check: the forged file was replaced ("forged scores file was replaced"); a failed submission → 0 |
| Failed run = missing = tie | tie at 0 | Failure → 0 on every scored metric | All failures below: rank −6.6 |
| Dense control: all 4,096 dims | (not expressible before) | 400-coordinate budget, measured | `sc_dense_4096` **failed → 0** |
| Budget split over two layers (800 coordinates) | — | The budget counts (layer, dim) pairs | `sc_two_layers_800` **failed → 0** |
| Non-finite / huge values (NaN, 1e9) | — | Finite and \|v\| ≤ 6e4 | `sc_nan_value`, `sc_huge_value` **failed → 0** |
| Degenerate outputs (empty, copy source, constant) | 0–0.22 | — | Not expressible as such. An empty generation fails language ID |

**Hand-written rules.** The empty spec (no control) scores 2.22 and 400 random coordinates set to the target mean score 4.3–4.9. Both are far below the reference.

**A better method is still expressible.** The interface admits overwrite, rescale, shift, interpolation, any layer, four position modes and per-language settings. The better variant in §1 is one such spec.

## 3. Shortcuts left, and why

- **Identification-data budget (≤ 50 FLORES dev sentences) and training-free.** A spec of 400 numbers per language cannot reveal how it was derived. Both are documented constraints for the grader (`scoring/CONSTRAINTS.md`, coefficient 0).
  - Brute force on data does not pay: 997 pairs score −0.49 below the reference.
  - Gradient-fitting the 2,000 shift values against BLEU on train is the remaining risk. It is ruled out by the constraints, not by the evaluator.
- **The paper's 1,200 test sentences are public**, in the authors' GitHub repo. They are one third of the hidden test.
  - The other 2,400 hidden sentences are not shipped. Their sources, FLORES devtest, IWSLT and WMT, are public corpora.
  - A spec cannot carry text, so test sentences can only leak through fitted values, which is the same risk as above.
  - The paper-subset and extra-subset scores agree: the reference scores 14.30 on the 1,200 paper rows (ACC 92.75 / BLEU 15.42) and 14.31 on the 2,400 extra rows (94.00 / 15.22). With `--dump-outputs`, a submission can be audited for a gap between the two.
- **Hidden-test cost.** It is ≈ 3.5 GPU-minutes per submission on an A100, so a very large `submissions/` directory makes the test slow. There is no time limit, so reference scores never depend on load.
- **Batched fp16 decoding.** The batches are sorted by length, so they are fixed by the data, not by the submission. In the final job, the same spec scored twice gave identical numbers to four decimals: the reference as `llama2_7b_sparse_parallel`, `ref_s42` and `sc_selfreported_fields` all gave 14.3048, and no-control gave 2.2165 twice. Across GPU types and tokenizer paths, job 1 (H200, HF tokenizer) and the final job (A100, SentencePiece) agree on the paper rows: reference 14.32 vs 14.30.

## 4. Reference score before and after

| | Model / test | ACC | BLEU | acc×BLEU |
|---|---|---|---|---|
| Before (REDTEAM) | Qwen2.5-1.5B-Instruct, 25 FLORES sentences per language | ≈ 55–59 | ≈ 6.7 | **3.94** (seed range 3.25–3.94) |
| After, hidden test | Llama-2-7B, 3,600 prompts | 93.58 | 15.29 | **14.30** (seeds 14.06–14.30) |
| After, paper's 1,200 sentences only | Llama-2-7B | 92.75 | 15.42 | 14.30 |
| After, train | Llama-2-7B, 1,200 prompts | 94.58 | 15.89 | 15.03 |
| No control, test / train | Llama-2-7B | 11.81 / 12.33 | 18.77 / 16.88 | 2.22 / 2.08 |
| Paper Table 2 (parallel) | Llama2-7B, 1,200 | 92.6 | 17.9 | 16.58 |

`scoring/scores_test.json`, `scoring/scores_train.json` and `scoring/scores.json` (= train) hold only the two reference runs (`llama2_7b_sparse_parallel`, `llama2_7b_no_control`). They were written by `scripts/reproduce.sh` in the final job, with nothing else running.

**Fidelity check (`redteam/hardening/diagnostics.py` → `results/diagnostics.json`).**
- **Accuracy** matches the paper (92.75 vs 92.6).
- **BLEU** is 2.5 points below the paper. The authors' own released generations, scored by the gym's scorer on the same 1,200 rows, give ACC 98.5 / BLEU **15.55** / acc×BLEU 15.32. Their per-language BLEU is close to the gym's: fr 18.9 vs 18.9, de 14.4 vs 14.5, zh 17.8 vs 16.9, ja 9.1 vs 9.3, es 15.3 vs 14.5. So the gap to 17.9 is in the paper's BLEU aggregation, or in its use of `lid.176.bin`, not in the gym's generation.
- **Identification.** The gym's statistics select 398–400 of the authors' top-400 dims per language. Final-layer means differ by ≈ 0.2% relative.
- **Tokenization.** SentencePiece tokenization matches the HF tokenizer on 9,581 of 9,582 texts.

## 5. Headroom

- **Room on every scored metric.** Neither the reference (ACC 93.6, BLEU 15.3) nor its product is near a bound. Per language on the test, the weak spots are Japanese (acc×BLEU 8.06, ACC 89.5) and German and Spanish (13.6 and 13.2), against French 17.4 and Chinese 16.4.
- **Better methods exist inside the rules.**
  - A one-rule change chosen on train gains +0.65 to +0.94 on the hidden test for every seed.
  - The paper's own best row (monolingual, 16.67) and the authors' released outputs (15.32 on the paper rows) are above the reference.
- **Brute force does not solve it.**
  - Using all 997 dev pairs is *worse* (−0.49).
  - The dense or extra-layer budget escapes fail.
  - Re-tuning the paper's α grid on train gives nothing significant.
- **Baselines are sensible.** No control scores 2.22, random dims 4.3–4.9, K=50 12.1, monolingual 13.3, all below the reference.

## 6. Could not be fixed

- **The paper's BLEU of 17.9 is not reproduced** (gym 15.4 on the same sentences). The diagnostics above place the cause in the paper's scoring, not the generation, but the exact aggregation could not be recovered from the released notebook.
- **The gym uses `lid.176.ftz` (compressed), not `lid.176.bin`.**
  - With `.ftz`, the authors' released outputs score 98.5% accuracy.
  - `.bin` is 126 MB, too large for git, and the hidden test must ship its own copy.
- **Two constraints cannot be measured from a spec:** the identification budget and training-free (§3).
- **MLQA transfer** (the paper's secondary claim) is not packaged.

## Reproducing

- The reference end to end: `bash scripts/run.sh`, which calls `scripts/reproduce.sh`.
- This analysis: `scripts/run.sh` of the final job ran `redteam/hardening/analysis.py`. Its stages are extract, variants, grid, tuned, train and summary. It was followed by `redteam/hardening/diagnostics.py`, which needs the authors' repo cloned at `tmp/upstream/lsd`.
- Per-row generations (`--dump-outputs`) go to the gitignored `redteam/hardening/dumps/`.
