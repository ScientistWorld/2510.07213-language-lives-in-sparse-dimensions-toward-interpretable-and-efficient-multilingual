# Overview

- **Paper ID:** 2510.07213
- **Title:** Language Lives in Sparse Dimensions: Toward Interpretable and Efficient Multilingual Control for Large Language Models
- **Domain:** NLP / LLM interpretability / multilingual generation control
- **TL;DR:** A small set of hidden-state dimensions can control an LLM's output language while largely preserving the meaning of what it generates.

## Short Summary

The paper addresses language control in multilingual generation. Given an English input and a translation prompt that does not name the target language, the model should generate in a chosen language without losing the meaning.
- **Method:** a training-free hidden-state intervention on sparse language-associated dimensions, identified from 50 sentences.
- **Evaluation:** English to French, German, Spanish, Chinese and Japanese. Metrics are language-ID accuracy, BLEU on the successful generations, and their product.

## Key Results (paper, Llama2-7B, Table 2)

| Method | ACC | BLEU | ACC×BLEU |
|---|---|---|---|
| Ours, monolingual | 91.1 | 18.3 | 16.67 |
| Ours, parallel | 92.6 | 17.9 | 16.58 |
| Neuron-Tang | 72.3 | 21.8 | 15.76 |
| Neuron-Kojima | 60.8 | 12.5 | 7.60 |

## This Gym

The gym runs the paper's own setting: Llama-2-7B base, the paper's prompt, decoding and language ID, and the authors' 1,200 test sentences inside a 3,600-sentence hidden test.

| Run (hidden test) | ACC | BLEU | ACC×BLEU |
|---|---|---|---|
| Parallel setting (the reference) | 93.6 | 15.3 | 14.30 |
| No control | 11.8 | 18.8 | 2.22 |

- Accuracy matches the paper. BLEU is about 2.5 points lower. The authors' own released outputs score 15.6 BLEU under the gym's scorer, so the gap is in how BLEU is aggregated, not in the generation (see `HARDENING.md`).
- A method is submitted as per-language hidden-state edits in `submissions/<name>/steering.json`. The evaluator applies them to the frozen model and scores the generations itself (`briefing/evaluation.md`).
