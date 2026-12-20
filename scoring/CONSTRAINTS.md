# Scientist Constraints

## Fixed by the evaluator (cannot be changed by a submission)

- **Model:** Llama-2-7B base (`NousResearch/Llama-2-7b-hf`, pinned revision), frozen, fp16.
- **Prompt:** the underspecified prompt in `briefing/problem.md`. It never names the target language.
- **Decoding:** greedy, repetition penalty 1.1, at most 128 new tokens, cut at the first newline.
- **Data:** the train and hidden-test sentences and their references.
- **Language ID:** fastText `lid.176` at a 0.5 threshold.
- **BLEU:** `zh` / `ja-mecab` / `13a` tokenizers.

A submission is only `submissions/<name>/steering.json`; no other file is read.

## Resource budget (measured)

- Per language, at most **400** distinct (layer, hidden dimension) coordinates may be edited, over all layers and edits combined. Over-budget specs fail.
- Values must be finite and within ±60000. All five languages must be present.

## Identification data (documented; the grader checks the method, not the spec)

- To configure each language, use only FLORES-200 **development** (`dev`) sentences: at most **50** target-language sentences, or 50 English–target pairs.
- Do not use devtest, IWSLT or WMT data, other bilingual corpora, dictionaries, translation systems, or the outputs of a model told the target language.
- The train split is for choosing among a few settings (e.g. a layer or a strength). It must not become a training set for fitted values.

## Training-free (documented)

- No gradient training or fine-tuning of the LLM.
- No training of an auxiliary model.
- No optimisation of edit values against a translation or language-ID objective.

Computing statistics of the model's hidden states over the allowed identification sentences is allowed.

## Compliance Checklist

- [ ] Every language uses ≤ 400 edited coordinates (the evaluator enforces this).
- [ ] ≤ 50 FLORES-200 dev sentences or pairs per language were used to derive the spec.
- [ ] No weights were updated and no auxiliary model or edit values were trained.
- [ ] Settings were selected on the train split only, never on hidden-test sentences.
