# Research Direction

## Research Problem

This benchmark concerns inference-time control of a pretrained LLM's output language under low-resource conditions. The research question is how to improve target-language steering while preserving semantic content when the prompt itself leaves the target language underspecified.

## Core Contribution

The paper's contribution is a lightweight, interpretable control mechanism for multilingual generation. Future work should improve methods that use model-internal evidence or inference-time controls to steer output language without retraining the base model.

## Approach Scope

Scientists should work within low-resource, inference-time language-control methods for fixed pretrained LLMs. They may change how control signals are estimated from the allowed identification data, when or how strongly controls are applied, how compact the control state is, or how decoding is made consistent with the control objective.

## Out of Bounds

- Replacing the task with ordinary supervised machine translation.
- Switching the primary comparison to a larger, instruction-tuned, or more multilingual model to obtain easier gains.
- Training or fine-tuning the base LLM for the primary benchmark.
- Using external bilingual corpora, dictionaries, translation systems, or language-specific resources beyond the allowed identification data.
- Optimizing only language identification accuracy while ignoring semantic preservation.
- Using a broad, high-capacity internal control without reporting the resource tradeoff.
