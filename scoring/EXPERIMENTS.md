# Experiment Overview

## main_multilingual_generation

This experiment asks whether a submission can make a frozen pretrained model (Llama-2-7B) answer in a requested language when the prompt does not name that language, without losing the meaning of the English input. It covers French, German, Spanish, Chinese and Japanese.

The evaluator itself generates from each submission on fixed sentences and scores the results:
- **Language accuracy:** did the output come out in the requested language?
- **BLEU:** for outputs that did, how close are they to a reference translation?
- **ACC×BLEU:** the product of the two, and the headline number. It rewards switching the language and keeping the meaning at the same time.

The constraint side of the claim is that control stays small and cheap:
- Per language, at most 400 edited hidden-state coordinates. This is measured; a run over it fails.
- A small identification corpus and no training. These are documented in `CONSTRAINTS.md`.

The visible train split and the hidden test use different sentences drawn the same way. Per-language numbers are reported for diagnosis but are not scored.
