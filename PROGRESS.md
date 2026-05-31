# Progress

## What Works

Documentation and scoring references for the reproduction gym have been drafted from the paper. The problem and evaluation briefings are method-agnostic, while the method briefing describes the paper algorithm.

The paper's core method is implemented in `method/language_dimensions.py`: it computes corpus mean hidden states, selects sparse Top-K language-specific dimensions in monolingual or parallel mode, and applies an inference-time transformer-layer hook that overwrites only those dimensions during generation.

The evaluator in `eval/evaluate_generation_control.py` reads JSONL generation artifacts and computes target-language accuracy with fastText language ID when available, BLEU on successful target-language generations, ACC*BLEU, and resource/constraint metrics.

Continuation audit on 2026-05-31 found that the first method job had not produced artifacts. `scripts/evaluate.sh` now passes `data/downloads/fasttext/lid.176.ftz` explicitly, and the evaluator prefers fastText with the paper's 0.5 threshold before falling back to other detectors.

## Results

`scoring/reference.json` records the paper's Llama2-7B Table 2 multilingual generation control values for Neuron-Kojima, Neuron-Tang, Ours (Monolingual), and Ours (Parallel), with ACC*BLEU derived as `ACC * BLEU / 100`.

The current real reproduced score in `scoring/scores.json` is the parallel Qwen2.5-1.5B-Instruct chat-template run: 54.0 ACC, 9.159 BLEU, and 4.946 ACC*BLEU. This is substantially stronger than the earlier monolingual run but remains below the paper's Llama2-7B parallel ACC*BLEU of 16.58.

## Remaining

The next compute job runs a focused 50-sentence evaluation of the best discovered parallel intervention setting against a no-intervention Qwen2.5-Instruct baseline on the same FLORES-200 devtest slice. This will establish whether the sparse intervention, rather than the substituted model and prompt alone, is responsible for the observed target-language control.

## Issues

The original Llama2 family is gated and not available in the current shared model cache. The first run uses a smaller open-weight multilingual causal LM already cached locally to verify the same algorithmic intervention.

No logs or checkpoint artifacts were present during continuation audit, and `action.yaml` had been changed to `done`; this turn resets it to submit a real GPU job.

Job `e2bde4b4-432` completed the language-dimension identification phase and wrote one artifact per target language, but generation failed before producing predictions. The failure was a hook shape bug: the code assigned a full hidden vector to the sparse selected-dimension slice. The hook now uses the selected target-language mean values, with compatibility for artifacts saved before this fix.

Job `ce5dee5b-44d` completed both identification and generation for the monolingual setting, producing 100 method generations in `checkpoints/language_dimensions/predictions_monolingual.jsonl`. Evaluation failed afterward because the Python fastText package hit a NumPy 2 compatibility error; `environment/setup.sh` now pins `numpy<2`, and the evaluator catches per-call detector failures.

Job `4d494856-f48` scored those generations successfully. The first reproduced configuration reached 25.0 ACC and 0.009 ACC*BLEU, far below the paper's Llama2-7B monolingual ACC*BLEU of 16.67 and not sufficient for `core_claim`. The next job performs the same paper intervention with the paper's top-400 dimensions and a small alpha grid, then keeps the best run by ACC*BLEU.

Job `e0f25a94-29d` failed before completing the first alpha candidate. `device_map="auto"` placed the hooked transformer layer on a different CUDA device than the first model parameter, so the intervention tensors were created on the wrong device. The hook now moves the sparse indices and values to the actual hidden-state device at hook time.

Job `846e43b3-31a` completed the top-400 alpha grid, but the best candidate still reached only 18.0 ACC and 0.026 ACC*BLEU. The outputs show severe degeneration under Qwen2.5-1.5B-Instruct. Aya23-8B, one of the paper's evaluated models, is gated from this environment, so the next run switches to the cached Qwen3-1.7B base model while preserving the same sparse-dimension overwrite algorithm. Because the failed outputs look like over-strong hidden-state forcing, the Qwen3 run sweeps both intervention layers and smaller scaling coefficients before selecting the best ACC*BLEU.

Job `d114ebeb-13a` was killed by the one-hour test-job timeout after completing most of the Qwen3-1.7B layer/alpha grid. The completed candidates were worse than Qwen2.5, with best observed ACC*BLEU 0.085, and the generations remained corrupted. The implementation was then corrected to apply the sparse overwrite to the current/last token hidden vector by default rather than every prompt token position, matching the paper's single-vector intervention equation more closely. The next run switches back to Qwen2.5-1.5B-Instruct with this corrected hook and a smaller layer/alpha grid.

Job `30b215c6-067` completed the corrected last-token monolingual grid on Qwen2.5-1.5B-Instruct. The best candidate was layer 19 with alpha 0.2, scoring 24.0 ACC, 0.159 BLEU, and 0.038 ACC*BLEU. This confirms the implementation runs cleanly and preserves the paper's constraints (50 identification sentences, 400 selected dimensions, training-free), but the result is still far below the paper's Llama2-7B monolingual ACC*BLEU of 16.67 and does not support `core_claim`.

Job `55603b64-952` completed the parallel chat-template grid. The best candidate was layer 19 with alpha 0.1, scoring 54.0 ACC, 9.159 BLEU, and 4.946 ACC*BLEU. French, Chinese, and Spanish showed clear target-language behavior, but German remained at 0 ACC and Japanese BLEU was 0 on detected target-language outputs. A no-intervention baseline is now implemented so the next run can quantify the intervention effect directly.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->

The paper evaluates Llama2-7B/13B, Llama3.1-8B, and Aya23-8B. The initial job uses Qwen2.5-1.5B-Instruct because the original Llama2 weights are gated and the cached Qwen model is small enough for a fast smoke reproduction. This changes the model resource, not the algorithm: the same hidden-state mean-difference Top-K selection and dimension-overwrite intervention are used.

After Qwen2.5-1.5B-Instruct produced degenerate generations, the next iteration uses the cached Qwen3-1.7B base model. This remains a model-resource substitution; the intervention procedure, identification data count, top-K selection, and evaluation protocol remain unchanged. Direct checks against Hugging Face showed the paper's Aya23-8B model redirects to a gated repository requiring credentials.

The initial job used `top_k=200` rather than 400 to keep the selected fraction comparable on a smaller model and reduce first-run risk. Subsequent jobs restored the paper's `top_k=400` constraint, and the current score file reports 400 selected dimensions.

The current run scripts use the Qwen2.5-Instruct chat template for generation prompts. This changes prompt formatting for the substituted instruct model only; the paper's task prompt content, hidden-dimension identification procedure, and sparse overwrite intervention remain unchanged. The raw prompt can still be selected with `USE_CHAT_TEMPLATE=0`.
