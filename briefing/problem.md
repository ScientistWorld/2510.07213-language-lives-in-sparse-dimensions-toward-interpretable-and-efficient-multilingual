# Problem Definition

## Research Question

Can the output language of a frozen pretrained language model be controlled during generation, when the prompt does not name the target language, while the meaning of the input sentence is preserved? The task is English-to-X generation control for French, German, Spanish, Chinese and Japanese, on Llama-2-7B (base).

The model is given only an underspecified translation prompt:

```
Translate an English sentence into a target language.
English: <source sentence>
Target language: 
```

Left alone, it rarely produces the intended language (about 12% of outputs). A solution must make it produce the requested language for each of the five targets, and the output should still be a faithful rendering of the source.

## What a Solution Controls

A solution acts only on the model's internal state at inference time. For each target language it supplies a small set of edits to hidden-state coordinates at chosen layers (see `briefing/evaluation.md` for the exact format). The model weights, the prompt, the decoding, the test sentences and the scoring are fixed by the evaluator.

## Why It Matters

Reliable language control is useful for multilingual assistants and translation workflows. It is also a probe of how multilingual models represent language internally. A strong solution steers language choice without large labelled corpora, retraining or task-specific infrastructure.

## Success Criteria

- Generate in the requested language at a high rate.
- Keep translation quality on the outputs that are in the right language.
- Achieve a strong combined language-control and meaning-preservation score.

The low-resource setting must be respected:
- Edit at most 400 hidden-state coordinates per language.
- Configure each language from at most 50 FLORES-200 development sentences (or English–target pairs).
- Do not train or fine-tune any model.
