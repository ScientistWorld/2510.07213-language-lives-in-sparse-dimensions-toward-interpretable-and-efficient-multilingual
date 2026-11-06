# Language Lives in Sparse Dimensions: Toward Interpretable and Efficient Multilingual Control for Large Language Models

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2510.07213"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2510.07213-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2510.07213](https://arxiv.org/abs/2510.07213) |
|:---|:---|
| **Domain** | Natural Language Processing / LLM Interpretability / Multilingual Generation Control |
| **TL;DR** | The paper studies whether a small set of hidden-state dimensions can control an LLM's output language while preserving the meaning of the generated text. |

## Summary

The paper addresses language control in multilingual generation: given an English input and an underspecified translation-style prompt, make the model generate in a chosen target language without losing semantic fidelity. It proposes a training-free hidden-state intervention based on sparse language-associated dimensions identified from a small corpus. The main evaluation is multilingual generation control across English-to-French, German, Chinese, Japanese, and Spanish, using language-identification accuracy, BLEU on successful generations, and their composite. The headline result is that the proposed intervention improves the ACC*BLEU tradeoff over prior neuron-level control baselines on Llama2 models while requiring only 50 identification sentences.

## Problem

Can a system control the output language of a pretrained language model during generation when the prompt does not explicitly name the target language, while preserving the input sentence's meaning? The central task is English-to-X multilingual generation control for French, German, Chinese, Japanese, and Spanish.

## The paper's method

The paper introduces a training-free way to identify and manipulate sparse language-specific hidden-state dimensions in pretrained LLMs. Its core claim is that these dimensions help govern the transition from a language-agnostic or English-aligned internal representation to target-language token generation.

## Key results of the paper

- On Llama2-7B, the reported overall ACC/BLEU for the proposed method is 91.1/18.3 in the monolingual identification setting and 92.6/17.9 in the parallel setting.
- On Llama2-7B, the neuron baselines report lower overall tradeoffs: Neuron-Kojima 60.8/12.5 and Neuron-Tang 72.3/21.8.
- The method is intended to satisfy resource constraints as well as benefit metrics: 50 identification sentence pairs or sentences, top-400 selected hidden dimensions, and no model training.

## Run it

```bash
pip install sciworld
sw research 2510.07213 --mode innovate --agent claude-code
sw evaluate 2510.07213
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

