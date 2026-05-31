# Problem Definition

## Research Question

Can a system control the output language of a pretrained language model during generation when the prompt does not explicitly name the target language, while preserving the input sentence's meaning? The central task is English-to-X multilingual generation control for French, German, Chinese, Japanese, and Spanish.

## Why It Matters

Reliable language control is useful for multilingual assistants, translation workflows, and interpretability benchmarks. A strong solution should steer language choice without requiring large labeled corpora, retraining, or excessive task-specific infrastructure.

## Success Criteria

A successful solution should generate text in the requested target language at a high rate, maintain translation quality for generations that are in the right language, and achieve a strong combined language-control and semantic-preservation score. It should also respect the low-resource setup: use only the fixed small identification corpus and the specified pretrained model, without training a new model or relying on external translation supervision beyond the allowed data.
