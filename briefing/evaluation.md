# Evaluation

## Metrics

- **ACC:** Percentage of generations identified as the intended target language. Higher is better.
- **BLEU:** Translation quality measured only on successful target-language generations. Higher is better.
- **ACC*BLEU:** Composite score computed as `ACC * BLEU / 100` when not reported directly. Higher is better because it rewards both language-control success and semantic preservation.
- **Identification sentence count:** Number of sentences or sentence pairs used to set up the method before inference. Lower is better under comparable accuracy and quality.
- **Controlled resource count:** Number of method-reported internal control resources used per target language, stored as `selected_dimension_count` for compatibility with the paper's metric table. Lower is better under comparable accuracy and quality.
- **Training-free indicator:** Whether the approach avoids gradient training or fitting model parameters. This should remain true for the paper's main claim.

## Baselines and Targets

The paper reference target is Table 2's Llama2-7B multilingual generation control setting averaged over English-to-French, German, Chinese, Japanese, and Spanish. The key paper comparisons are Neuron-Kojima, Neuron-Tang, and the paper's two reported identification regimes: monolingual and parallel. Reference values are recorded in `scoring/reference.json`.

The packaged core reproduction uses the same task, languages, metrics, low-resource identification budget, and no-training constraints, but fixes the runnable benchmark to Qwen2.5-1.5B-Instruct because the paper's Llama2/Aya checkpoints are gated in this environment. It scores the submitted control method against a no-control baseline on the same substituted checkpoint.

## Evaluation Protocol

Use the multilingual generation control prompt format from the paper's benchmark: an English sentence is given in a translation-style prompt with the target-language field left underspecified. Evaluate the generated output against the intended language direction.

For direct paper reproduction, evaluate on the same 100 sampled test sentences per available dataset from FLORES-200, IWSLT2017, and WMT, omitting dataset-language pairs that are unavailable and averaging over the remaining datasets.

For the packaged core benchmark in this workspace, evaluate 50 FLORES-200 devtest sentences per target language. Language success is judged with the fastText language identification classifier using a confidence threshold of 0.5; the evaluator now fails if this configured detector is unavailable, so scores do not silently switch to a different detector. Report each target language and the overall average. For fair comparison within this gym, keep the substituted pretrained model, test samples, target languages, decoding policy, and identification-data budget fixed.
