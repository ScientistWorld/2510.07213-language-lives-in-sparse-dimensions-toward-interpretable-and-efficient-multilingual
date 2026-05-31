# Experiment Overview

These experiments evaluate multilingual generation-control artifacts in a method-agnostic way. Each experiment consumes submitted generations and checks whether outputs use the requested language while preserving overlap with the provided references.

## main_multilingual_generation

Tests whether submitted generations for this benchmark setting satisfy the requested target-language condition and remain close to the reference outputs. The metrics report target-language accuracy, corpus BLEU, and their product so systems must balance controllability with generation quality.

The same result row also records the constraint side of the claim: the amount of identification data used, the number of controlled representation dimensions, and whether the system remains training-free.
