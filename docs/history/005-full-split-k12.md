# Establishing the K–12 reference on the full validation split

The [December K–6 experiment](004-lens-aware-classifier.md) scored 128 selected images. Moving to CCSS K–12 changed both the ontology and the tasks. The new reference uses the official splits intact so future candidates can be compared on the same images. Training started with a fresh 1,340-output head. The K–6 head had 1,311 outputs in a different label order.

On December 11, 2026, [full-split preparation](https://github.com/christian-bick/edugraph-classify/commit/865d5aeb6351174e6f3eda62550abfb9e8415856) added an explicit `"all"` selection for each split. The worker [streams predictions](https://github.com/christian-bick/edugraph-classify/commit/1510d7513f5bf6769e91aa9dbcb451b66eb56b2e) once per image. All 1,362 validation images contribute to both selection and reporting. That makes this a validation benchmark with no separate test result. [Training procedure](../runpod-training.md#local-preparation-and-explicit-launch) · [Cohort rules](../evaluation.md#eval-1--assign-the-cohort-before-selecting-a-model)

The December 13 release pairs the language adapter with the learned classifier head. Its predictor applies the threshold to every label. Released lenses determine which predictions can be assessed against each image’s gold. The existing Imagine GGUF still serves the earlier K–6 model. [K–12 release record](artifacts/2026-12-13-k12-baseline.md) · [Open work](../plan/README.md)

The [full GGUF replay](artifacts/2026-12-13-k12-gguf-validation.md) kept the learned head and changed the backbone format. Q4_K_M lost 14 exact sets relative to the native model. Imagine’s K–6 validator rejected 281 of its responses, so the serving integration still needs the K–12 vocabulary.
