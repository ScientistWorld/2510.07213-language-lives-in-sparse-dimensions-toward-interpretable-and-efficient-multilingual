# Experiment Overview

These experiments evaluate multilingual generation-control artifacts in a method-agnostic way. Each experiment consumes submitted generations and checks whether outputs use the requested language while preserving overlap with the provided references.

## identification_efficiency

Tests the low-resource setup by recording how many identification examples were used before generation. Lower counts are better when language-control quality remains comparable.

## multilingual_generation_control

Tests whether submitted generations for this benchmark setting satisfy the requested target-language condition and remain close to the reference outputs. The metrics report target-language accuracy, corpus BLEU, and their product so systems must balance controllability with generation quality.

## sparsity_constraint

Tests whether a submission preserves the sparse-control constraint by reporting how many controlled dimensions or units it uses. Lower counts are better when generation quality remains comparable.

## training_free_constraint

Tests whether a submission keeps the benchmark's no-training condition. This guards against improving language control by fitting new model parameters or an auxiliary controller.
