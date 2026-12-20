# Paper's Method

## Key Contribution

The paper introduces a training-free way to find and manipulate sparse language-specific dimensions of a pretrained LLM's hidden states. Its core claim is that a few hundred such dimensions govern the transition from a language-agnostic or English-aligned internal representation to target-language token generation.

## Approach

1. **Corpus means.** For each language, the hidden state at every layer is averaged over all tokens and then over a small identification corpus. The corpus is 50 FLORES-200 dev sentences, sampled with a seed.
2. **Selecting dimensions.** Hidden dimensions are ranked by the absolute difference of two corpus means, and the top `K = 400` are kept.
   - In the *parallel* setting, the two means are English and the target language, at the final layer. The final layer here is the residual stream entering the last block's MLP.
   - In the *monolingual* setting, the two means are an intermediate layer of the target language and its final layer.
   - Llama-2-7B has two massive-activation dimensions (1415 and 2533); these are excluded.
3. **Intervention.** At one intermediate layer (paper layer 19 = output of decoder block 18), the selected dimensions are overwritten with `α ×` the target language's final-layer mean (`α = 0.4`). This happens at every position, during both prompt encoding and generation. All other dimensions are left untouched.

The layer and `α` are chosen by grid search. The paper's main setting is 50 sentences or pairs, `K = 400`, a single layer and no training.

In this gym, the method is `method/language_dimensions.py`, run by `scripts/method.sh`:
- `extract` computes the corpus means.
- `build` writes the resulting edits as `submissions/<name>/steering.json`: `scale = 0` and `shift = α · mean` on the selected indices, at the chosen block, with `positions = all`.

## Main Claims

- **Primary claim:** sparse hidden-dimension interventions steer the output language while preserving meaning. On the ACC×BLEU tradeoff they beat prior neuron-level controls on multilingual generation control.
- **Resource efficiency:** the dimensions can be identified from about 50 monolingual sentences or parallel pairs, without training.
- **Interpretability:** the selected dimensions are sparse, overlap across languages, and stay useful over several intervention layers.
- **Secondary:** transfer to MLQA-style cross-lingual answer generation (not packaged in this gym).
