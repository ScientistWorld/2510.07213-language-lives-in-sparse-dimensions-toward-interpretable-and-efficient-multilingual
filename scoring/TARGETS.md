# Evaluation Targets

## Primary: main_multilingual_generation

Tests whether a method can steer a fixed pretrained model to generate in the intended target language while preserving the source sentence meaning. The paper reference is Llama2-7B over FLORES/IWSLT/WMT; the packaged core benchmark fixes Qwen2.5-1.5B-Instruct and 50 FLORES-200 devtest sentences per target language because the paper's original checkpoints are gated in this environment.

- **Metric:** `acc_bleu` (higher is better)
- **Supporting metrics:** `acc`, `language_accuracy`, and `bleu` (higher is better)
- **How to run evaluation:** Run the multilingual generation control benchmark for English-to-French, German, Chinese, Japanese, and Spanish and average over the fixed benchmark samples. Direct paper comparisons should use the paper's FLORES/IWSLT/WMT sample regime; packaged-score comparisons should use the FLORES-only sample regime in `scripts/reproduce.sh`.

## Constraint: main_multilingual_generation.identification_sentence_count

Tests whether the method preserves the low-resource setup used to configure language control.

- **Metric:** `identification_sentence_count` (lower is better, with the paper target at 50)
- **How to run evaluation:** Count the number of identification sentences or sentence pairs used per target language before inference.

## Constraint: main_multilingual_generation.selected_dimension_count

Tests whether the method keeps the controlled representation subset sparse rather than relying on broad hidden-state replacement.

- **Metric:** `selected_dimension_count` (lower is better under comparable task performance, with the paper target at 400)
- **How to run evaluation:** Count the number of hidden dimensions selected or directly controlled per target language.

## Constraint: main_multilingual_generation.training_free

Tests whether the method avoids model training or learned parameter fitting in the main benchmark setting.

- **Metric:** `training_free` (must be true)
- **How to run evaluation:** Verify that the method uses the fixed pretrained model and does not update model weights, train auxiliary models, or fit task-specific learned parameters.
