# Roll out the K–12 classifier in Imagine

The [published Q4_K_M release](../history/artifacts/2026-12-13-k12-imagine-local.md) passed local integration through Chrome with ontology 0.40.0. The [full-split comparison](../history/artifacts/2026-12-13-k12-gguf-validation.md) measured the model on an H100. The production K–6 predictor, backend and browser build remain the rollback reference.

## Remaining checks

| Owner | Evidence for the production decision |
| --- | --- |
| Classifier | Build the [L4 image](../../containers/gcp-gguf-inference/k12.md) from the verified release. Measure startup, peak GPU memory, latency and request concurrency on the target hardware. Recheck the raw Grade 7 prediction, including `InverseElement`, and the worked geometry solution. Record any differences from the [local receipt](../../experiments/imagine-k12-local-20261213.json). |
| Imagine server | Pair a zero-traffic predictor and backend using `qwen38_gguf_k12_v1` and `edugraph_v040`. Check the classifier response, URI resolution, ontology digest, taxonomy and disabled search. Confirm the K–6 backend still reaches its own predictor. |
| Imagine web | Exercise the K–12 preview against that backend. Verify both the built-in image and the pinned Grade 7 upload, visible labels, session isolation and model link. Preserve the tested browser build for promotion. |
| Release owner | Review the [handoff](../model-to-production.md#4-hand-off-the-verified-release), costs and rollback targets. After authorization, switch the compatible services and tested browser build, repeat live checks and record revisions, digests and rollback window. |

Provider builds, deployment and traffic changes require separate authorization. [Optional-label inference masking](optional-label-inference-masking.md) stays independent of this rollout.
