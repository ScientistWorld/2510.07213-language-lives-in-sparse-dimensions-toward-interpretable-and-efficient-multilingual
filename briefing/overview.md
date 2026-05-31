# Overview

- **Paper ID:** 2510.07213
- **Title:** Language Lives in Sparse Dimensions: Toward Interpretable and Efficient Multilingual Control for Large Language Models
- **Domain:** Natural Language Processing / LLM Interpretability / Multilingual Generation Control
- **TL;DR:** The paper studies whether a small set of hidden-state dimensions can control an LLM's output language while preserving the meaning of the generated text.

## Short Summary

The paper addresses language control in multilingual generation: given an English input and an underspecified translation-style prompt, make the model generate in a chosen target language without losing semantic fidelity. It proposes a training-free hidden-state intervention based on sparse language-associated dimensions identified from a small corpus. The main evaluation is multilingual generation control across English-to-French, German, Chinese, Japanese, and Spanish, using language-identification accuracy, BLEU on successful generations, and their composite. The headline result is that the proposed intervention improves the ACC*BLEU tradeoff over prior neuron-level control baselines on Llama2 models while requiring only 50 identification sentences.

## Key Results

- On Llama2-7B, the reported overall ACC/BLEU for the proposed method is 91.1/18.3 in the monolingual identification setting and 92.6/17.9 in the parallel setting.
- On Llama2-7B, the neuron baselines report lower overall tradeoffs: Neuron-Kojima 60.8/12.5 and Neuron-Tang 72.3/21.8.
- The method is intended to satisfy resource constraints as well as benefit metrics: 50 identification sentence pairs or sentences, top-400 selected hidden dimensions, and no model training.
