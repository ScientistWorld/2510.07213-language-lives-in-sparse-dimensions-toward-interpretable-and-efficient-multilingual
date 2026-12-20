# Research Direction

## Research Problem

This benchmark concerns inference-time control of a frozen LLM's output language under low-resource conditions. How can target-language steering be improved while preserving meaning, when the prompt leaves the target language unspecified?

## Core Contribution

The paper's contribution is a lightweight, interpretable control mechanism: a few hundred hidden-state coordinates, set from a few dozen sentences, are enough to switch the output language. Future work should improve this kind of sparse, statistics-based internal control.

## Approach Scope

Scientists work within the `sparse-steering-v1` interface: per-language edits of at most 400 hidden-state coordinates of the frozen Llama-2-7B. Within it, they may change:
- how the controlled coordinates and their values are estimated from the allowed identification data;
- which layer(s) and positions are edited;
- whether coordinates are overwritten, rescaled or shifted;
- how strongly each language is controlled.

## Out of Bounds

- Changing the model, prompt, decoding or scoring. These are fixed by the evaluator.
- Training or fine-tuning the LLM, or fitting edit values by gradient descent against translation or language-ID objectives.
- Using data beyond 50 FLORES-200 dev sentences or pairs per language, or any test-split sentences.
- Optimising language accuracy alone while ignoring meaning preservation. `acc_bleu` is the primary score.
