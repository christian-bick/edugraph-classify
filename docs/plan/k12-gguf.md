# Verify the K–12 GGUF successor for Imagine

Keep the [K–6 release](../history/artifacts/2026-10-26-imagine-k6-rollout.md) available while testing the [K–12 adapter and head](../history/artifacts/2026-12-13-k12-baseline.md). A standard llama.cpp chat request generates text and bypasses the classifier. The [local comparison](../model-to-production.md#local-k12-gguf-comparison) runs the FP32 head against the final prompt token of a GGUF backbone.

## What validation established

The [full validation replay](../history/artifacts/2026-12-13-k12-gguf-validation.md) verified both builds and covered the same 1,362 images as native inference. BF16 scored 1,145 exact sets and Q4_K_M scored 1,139 against the native 1,153. All responses were valid for K–12. Imagine’s K–6 response validator rejected 281 Q4_K_M responses in an offline check.

## Release checks

| Owner | Evidence needed before publication |
| --- | --- |
| Classifier and Imagine | Choose the precision using the paired results and target memory budget. Serve the final-token embedding and FP32 head behind the existing single-image chat interface. Check that JPEG rendering happens once and that the returned message contains only `areas`, `scopes` and `abilities` in its JSON content. |
| Imagine server | Pin a K–12 profile with the 0.40.0 ontology, prompt, schema and fixtures. Replay the saved responses through the new validator and exercise `/classify` with the [Grade 7 smoke candidate](../history/artifacts/2026-12-13-k12-gguf-validation.md#imagine-compatibility). Confirm the application resolves the `InverseElement` URI. Preserve every thresholded prediction. [Optional-label inference masking](optional-label-inference-masking.md) is a separate decision. |
| Classifier and Imagine | Review the paired evidence and an end-to-end smoke image with expected outputs. Prepare an independently loadable release including the head and runtime instructions, license and provenance. Verify the prior K–6 revision remains usable for rollback. |

Publish to the existing [GGUF repository](https://huggingface.co/christian-bick/EduGraph-Classifier-Qwen3.8-27B-GGUF) only after compatibility is demonstrated and publication is authorized. Keep the application cutover separate from model publication.
