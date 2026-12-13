# Selecting checkpoints with partial label supervision

The October classifiers learned to generate the full gold label set as JSON. When a dataset release supplies optional annotation families, treating every omitted label as a negative gives incorrect feedback. For example, an exercise can specify the operand width while leaving its numerical range unannotated. The range prediction on that image supplies no evidence for or against the classifier.

The December experiments trained a single-pass classifier with one output per eligible label. The released catalog and each image’s gold determine which outputs receive supervision. Checkpoint selection applies the same rule to exact-set match and micro-F1. Inference still scores every eligible label and returns the three explicit dimension arrays. The classifier head travels with its language adapters. [Training policy](../runpod-training.md#pinned-training-policy) · [Evaluation contract](../evaluation.md#eval-2--score-explicit-dimension-aware-sets)

## December 5 K–6 result

The December 5 run established the lens-aware method on K–6 and preserved a reproducible checkpoint and selection result. The [December 5 record](artifacts/2026-12-05-lens-aware-checkpoint.md) covers the corrected fraction annotations and 128 selection images. The [K–12 reference](005-full-split-k12.md) carried the method forward to a different ontology and validation cohort.
