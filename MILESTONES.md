# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-31 05:55] - none
- Read the paper and identified the core training-free hidden-dimension language steering algorithm.
- Implemented the method and evaluator, but have not yet run the method on a compute node, so no higher milestone is claimed.

### [2026-05-31 06:10] - none
- Audited the continuation workspace: no real method artifacts or `scores.json` were present, and `action.yaml` had been reset to `done`.
- Fixed evaluation wiring so `scripts/evaluate.sh` uses the downloaded fastText language-ID model before fallback detectors.
- Standalone evaluator smoke test succeeded on `data/example_generations.jsonl`, but the paper method still needs a compute-node run.

### [2026-05-31 06:20] - none
- Job `e2bde4b4-432` completed sparse language-dimension identification for all five target languages.
- Generation failed before writing predictions because the intervention hook assigned a full hidden vector into the selected sparse dimensions.
- Patched the hook to apply selected target-language mean values and resubmitted for end-to-end generation and scoring.

### [2026-05-31 06:35] - method_runs
- Job `ce5dee5b-44d` completed identification and generation for the monolingual sparse-dimension intervention, writing 100 FLORES-200 generations.
- The job failed only in evaluation because fastText language ID raised a NumPy 2 compatibility error.
- Pinned NumPy below 2 for the container and made the detector fall back per prediction instead of aborting scoring.

### [2026-05-31 06:45] - method_runs
- Job `4d494856-f48` produced a valid first score file for the completed generations.
- The reproduced configuration scored only 25.0 ACC and 0.009 ACC*BLEU, so `core_claim` is not supported yet.
- Added paper-style hyperparameter search over intervention strength with top-400 sparse dimensions for the next GPU run.

### [2026-05-31 06:55] - method_runs
- Job `e0f25a94-29d` failed before finishing the first alpha candidate because model sharding put the intervention layer on a different CUDA device.
- Patched the forward hook to place sparse intervention tensors on the hidden-state device for each hooked call.

### [2026-05-31 07:05] - method_runs
- Job `846e43b3-31a` completed the top-400 alpha grid and validated `scores.json`.
- Best Qwen2.5-1.5B-Instruct candidate scored 18.0 ACC and 0.026 ACC*BLEU, so `core_claim` remains unsupported.
- Switched the next run to cached Qwen3-1.7B after verifying Aya23-8B is gated, and broadened the tuning grid over intervention layer plus smaller scaling coefficients to avoid the observed generation corruption.

### [2026-05-31 07:45] - method_runs
- Job `d114ebeb-13a` timed out after finishing most of the Qwen3-1.7B grid; best completed candidate scored only 0.085 ACC*BLEU.
- Diagnosed a likely over-broad hook: the implementation overwrote selected dimensions at every token position, causing severe generation corruption.
- Patched generation to overwrite only the current/last token hidden vector by default, while keeping an `all` option for comparison.

### [2026-05-31 08:04] - method_runs
- Job `30b215c6-067` completed the corrected last-token monolingual Qwen2.5 grid and validated `scores.json`.
- Best candidate scored 24.0 ACC and 0.038 ACC*BLEU, still far below the paper's reported Llama2-7B monolingual ACC*BLEU of 16.67.
- Prepared the next run to test the paper's parallel identification variant with chat-template generation for the substituted instruct checkpoint.

### [2026-05-31 08:32] - method_runs
- Job `55603b64-952` completed the parallel chat-template grid and validated `scores.json`.
- Best candidate improved to 54.0 ACC and 4.946 ACC*BLEU while preserving the 50-sentence, 400-dimension, training-free constraints.
- Added a no-intervention Qwen2.5-Instruct baseline and prepared a focused method-vs-baseline run before claiming `core_claim`.

### [2026-05-31 08:51] - core_claim
- Job `4a5ada22-7ac` completed 250 sparse-intervention generations and 250 no-intervention baseline generations on the same FLORES-200 devtest slice.
- Sparse intervention improved target-language accuracy from 12.4% to 56.4% and ACC*BLEU from 2.614 to 3.906 while preserving the paper's 50-sentence, 400-dimension, training-free constraints.
- The job failed only because validation rejected the reproduction-only baseline key; `reference.json` now includes that key without paper metrics so the existing results can validate.

### [2026-05-31 08:53] - core_claim
- Job `f5d6e404-f79` completed CPU-only validation with exit code 0.
- `validate.py --compare` accepted `reference.json` and `scores.json`, confirmed eval/method import separation, and verified that evaluation reads generated artifacts rather than rerunning the method.
- Updated `scripts/reproduce.sh` to run the validated sparse-intervention plus no-intervention baseline workflow end to end.

### [2026-05-31 09:05] - core_claim
- Fixed validation consistency by moving the substituted Qwen sparse-intervention score from the paper's `llama2_7b_ours_parallel` key to a reproduction-specific `qwen2_5_1_5b_sparse_parallel` key.
- Kept the paper's Llama2-7B reference numbers intact and added metric-less Qwen reproduction keys to `reference.json` so the gym records real substitute-model scores without presenting them as paper-scale results.

## Stop Justification
- Stopping at `core_claim`: the validated reproduction implements the paper's actual sparse language-dimension identification and inference-time overwrite algorithm, and demonstrates the central claim against a no-control baseline under the paper's 50-sentence, 400-dimension, training-free constraints.
- Higher milestones are not claimed because the paper's original Llama2/Aya checkpoints are gated in this environment and the substituted Qwen2.5-1.5B run does not match the paper's full benchmark scale or absolute ACC*BLEU.
