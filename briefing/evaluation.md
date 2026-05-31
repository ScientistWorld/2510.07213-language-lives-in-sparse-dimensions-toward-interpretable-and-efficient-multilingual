# Evaluation

## Metrics

- **ACC:** Percentage of generations identified as the intended target language. Higher is better.
- **BLEU:** Translation quality measured only on successful target-language generations. Higher is better.
- **ACC*BLEU:** Composite score computed as `ACC * BLEU / 100` when not reported directly. Higher is better because it rewards both language-control success and semantic preservation.
- **Identification sentence count:** Number of sentences or sentence pairs used to set up the method before inference. Lower is better under comparable accuracy and quality.
- **Selected dimension count:** Number of hidden dimensions selected or controlled per target language. Lower is better under comparable accuracy and quality.
- **Training-free indicator:** Whether the approach avoids gradient training or fitting model parameters. This should remain true for the paper's main claim.

## Baselines and Targets

The main reference target is Table 2's Llama2-7B multilingual generation control setting averaged over English-to-French, German, Chinese, Japanese, and Spanish. The key comparisons are Neuron-Kojima, Neuron-Tang, and the paper's two reported identification regimes: monolingual and parallel. Reference values are recorded in `scoring/reference.json`.

## Evaluation Protocol

Use the multilingual generation control prompt format from the paper's benchmark: an English sentence is given in a translation-style prompt with the target-language field left underspecified. Evaluate the generated output against the intended language direction.

For each target language, evaluate on the same 100 sampled test sentences per available dataset from FLORES-200, IWSLT2017, and WMT, omitting dataset-language pairs that are unavailable and averaging over the remaining datasets. Language success is judged with a fastText language identification classifier using a confidence threshold of 0.5. Report each target language and the overall average. For fair comparison, keep the pretrained model family, test samples, target languages, decoding policy, and identification-data budget fixed.
