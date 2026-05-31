# Paper's Method

## Key Contribution

The paper introduces a training-free way to identify and manipulate sparse language-specific hidden-state dimensions in pretrained LLMs. Its core claim is that these dimensions help govern the transition from a language-agnostic or English-aligned internal representation to target-language token generation.

## Approach

The method first collects sentence-level hidden representations by averaging token representations over a small identification corpus. In the monolingual setting, it compares a target-language sentence's intermediate-layer mean representation with its final-layer mean representation. In the parallel setting, it compares final-layer mean representations for English and target-language parallel sentences. In both cases, it ranks hidden dimensions by absolute corpus-level mean difference and keeps the top `K` indices as language-specific dimensions for that target language.

At inference time, the model receives an English source sentence in the multilingual generation control prompt. At a chosen intermediate layer, the method overwrites only the selected dimensions with scaled target-language corpus mean values, leaving all other hidden dimensions unchanged. The scale coefficient controls intervention strength, and the paper grid-searches the intervention layer and scale.

The main paper setting uses 50 FLORES-200 development sentences or sentence pairs to identify dimensions, selects `K = 400` dimensions per language, and applies single-layer interventions during generation.

## Main Claims

- **Primary claim:** Sparse hidden-state dimension interventions can steer target-language generation while preserving semantic content better than prior neuron-level controls on the main multilingual generation control benchmark.
- **Resource-efficiency claim:** The dimensions can be identified with about 50 monolingual or parallel sentences and without training.
- **Interpretability claim:** The selected dimensions are sparse, show cross-language overlap patterns, and remain useful across multiple intervention layers.
- **Secondary claim:** The same intervention idea has non-trivial transfer to MLQA-style cross-lingual answer generation, although QA task performance drops relative to an unintervened English baseline.
