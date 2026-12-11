# Selecting checkpoints with partial label supervision

The October classifiers learned to generate the full gold label set as JSON. When a dataset release supplies optional annotation families, treating every omitted label as a negative gives incorrect feedback. For example, an exercise can specify the operand width while leaving its numerical range unannotated. The range prediction on that image supplies no evidence for or against the classifier.

The December experiments trained a single-pass classifier with one output per eligible label. The released catalog and each image’s gold determine which outputs receive supervision. Checkpoint selection applies the same rule to exact-set match and micro-F1. Inference still scores every eligible label and returns the three explicit dimension arrays. The classifier head travels with its language adapters. [Training policy](../runpod-training.md#pinned-training-policy) · [Evaluation contract](../evaluation.md#eval-2--score-explicit-dimension-aware-sets)

The December 5 run established the lens-aware method on K–6 and preserved a reproducible checkpoint and selection result. The first K–12 run carries that method forward and will establish its own reference on the complete official validation split. [December 5 checkpoint and evidence](artifacts/2026-12-05-lens-aware-checkpoint.md) · [K–12 pipeline](../plan/ccss-k12-dataset.md)
