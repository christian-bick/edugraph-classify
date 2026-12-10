# 002 · Comparing serving exports on the training checkpoint’s validation images

Landed 2026-10-04 and 2026-10-05 with the controlled GGUF replay (`c205a81`) and completed merged-BF16 diagnostic (`60e2e2b`).

The A40 run selected an NF4-plus-adapter checkpoint. Imagine would serve a merged, quantized export through llama.cpp. To measure how predictions changed along that path, the team replayed the 64 selection images with their original gold labels, prompt and closed vocabulary. The checkpoint’s 250-image final assessment remained a separate result. [First full training baseline](001-full-training-baseline.md)

The first GGUF run matched all gold labels on 19 of the 64 images. Its request put the schema properties in alphabetical order, and all 384 responses followed that order. Changing the request to the training order, `areas`, `scopes`, `abilities`, raised exact-set match to 37/64 with identical merged and GGUF file hashes. This made the order presented to the decoder part of the serving contract even though the evaluator compares sets. [L40S GGUF benchmark and controlled replay](artifacts/2026-10-04-gguf-benchmark.md)

The merged BF16 model scored 40/64, compared with 43/64 for the selected checkpoint. Saved predictions showed five previously correct images becoming incorrect and two previously incorrect images becoming correct. Moving from BF16 to GGUF also changed the runtime and constrained decoder, which limits attribution of the remaining difference to quantization. The project now compares per-image regressions and recoveries against the original cohort, verifies the merged weight hashes, and reports the measured score for each format. [A100 merged-BF16 diagnostic](artifacts/2026-10-05-bf16-benchmark.md) · [Evaluation contract](../evaluation.md)
