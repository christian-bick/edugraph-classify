# Verify the K–12 GGUF successor for Imagine

Keep the [K–6 release](../history/artifacts/2026-10-26-imagine-k6-rollout.md) available while testing the [K–12 adapter and head](../history/artifacts/2026-12-13-k12-baseline.md). A standard llama.cpp chat request generates text and bypasses the classifier. The [local comparison](../model-to-production.md#local-k12-gguf-comparison) runs the FP32 head against the final prompt token of a GGUF backbone.

## What the local checks establish

The client reproduced the prepared image hashes and prompt lengths on all 1,362 validation rows. Decoding the transported PNG through the published processor yielded the same pixel tensors as the native JPEG path. Both 27B GGUF precisions were built locally. The [two-image Q4_K_M smoke test](../history/artifacts/2026-12-13-k12-baseline.md#local-gguf-smoke-test) exercised the head and found three raw label differences outside the assessed families.

## Release checks

| Owner | Evidence needed before publication |
| --- | --- |
| Classifier | Verify the candidate files against the [build receipt](../../experiments/gguf-qwen38-27b-k12-v1-local-smoke.json) on the evaluation host. Confirm that the final prompt token and image span match the native inputs and record hardware and runtime settings. |
| Classifier | Pair both candidates with the native predictions on all 1,362 official validation images. Report [lens-aware exact sets](../evaluation.md), per-image gains and regressions, raw outputs, score shifts, invalid results, latency and memory. Review any accuracy or output differences against the native 1,153 exact sets. |
| Imagine server | Exercise the existing single-image request through the serving integration. Confirm the returned JSON contains only `areas`, `scopes` and `abilities` and that the application resolves the K–12 ontology identifiers. Preserve every thresholded prediction. [Optional-label inference masking](optional-label-inference-masking.md) is a separate decision. |
| Classifier and Imagine | Review the paired evidence and an end-to-end smoke image with expected outputs. Prepare an independently loadable release including the head and runtime instructions, license and provenance. Verify the prior K–6 revision remains usable for rollback. |

Publish to the existing [GGUF repository](https://huggingface.co/christian-bick/EduGraph-Classifier-Qwen3.8-27B-GGUF) only after compatibility is demonstrated and publication is authorized. Keep the application cutover separate from model publication.
