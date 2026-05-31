# Scientist Constraints

## Model

Use the same pretrained model for the primary benchmark comparison: Llama2-7B with its standard released weights. The paper's main claim is about language-control methodology under a fixed pretrained LLM, not gains from switching to a larger or more multilingual model.

## Data

Use only the fixed small identification corpus drawn from FLORES-200 development data for configuring target-language control. The main setting allows 50 target-language monolingual sentences or 50 English-target parallel sentence pairs per target language. Do not add external translation corpora, larger identification pools, or task-specific human-labeled data for the primary benchmark.

## Evaluation

Evaluate on English-to-French, English-to-German, English-to-Chinese, English-to-Japanese, and English-to-Spanish multilingual generation control using the fixed sampled test sentences from FLORES-200, IWSLT2017, and WMT where available. Keep the language identification threshold at 0.5 and report ACC, BLEU, and ACC*BLEU.

## Resource Budget

The primary submission must remain training-free with respect to the pretrained LLM and must not train an auxiliary language-control model. It may compute statistics from the allowed identification corpus. The number of selected or directly controlled hidden dimensions per language must be reported and compared against the paper's 400-dimension setting.

## Compliance Checklist

- [ ] Primary benchmark uses Llama2-7B standard pretrained weights
- [ ] No external identification or training data beyond the allowed FLORES-200 development samples
- [ ] At most 50 identification sentences or sentence pairs per target language for the main setting
- [ ] Evaluation covers the five target languages: French, German, Chinese, Japanese, and Spanish
- [ ] ACC, BLEU, and ACC*BLEU are reported for each method
- [ ] Language identification uses the 0.5 confidence threshold
- [ ] No pretrained LLM weight updates are performed
- [ ] No auxiliary language-control model is trained for the primary benchmark
- [ ] Selected or controlled dimension count is reported
