# Verification Report

> Updated 2026-12-20 for the hardened Llama-2-7B gym. The earlier report, which covered the Qwen2.5-1.5B gym, is superseded.

## What was verified

- **Algorithm.** `method/language_dimensions.py` implements the paper's computation. It takes corpus means of hidden states over 50 FLORES-200 dev sentences, selects the top-400 dims by |mean_en − mean_lang| at the final layer, excluding the massive-activation dims, and overwrites them with α·mean_lang at one layer for every position. The extraction points, layer indexing, prompt and decoding were checked against the authors' code (commit `9cb1c27`).
  - The gym's statistics select 398–400 of the authors' top-400 dims per language.
  - The authors' released statistics score the same as the gym's: 14.35 vs 14.30.
- **Reproduction.** The final job `ded48d53-6e1` ran `scripts/reproduce.sh` alone and exited with rc 0, and `validate.py` passed.
  - The parallel setting scores 93.58 ACC / 15.29 BLEU / 14.30 ACC×BLEU on the hidden test, against 11.81 / 18.77 / 2.22 for no control.
  - On the paper's 1,200 sentences it scores 92.75 / 15.42 / 14.30; the paper reports 92.6 / 17.9 / 16.58.
  - The BLEU gap is explained in `HARDENING.md` §4.
- **The test rewards better methods and resists shortcuts.** See `HARDENING.md` §1–§2.

## Final Judgment

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium-high
- Key limitations:
  - BLEU is about 2.5 below the paper's Table 2 on the same sentences, because of how the paper aggregates BLEU.
  - The identification budget and training-free constraints are documented, not measurable.
