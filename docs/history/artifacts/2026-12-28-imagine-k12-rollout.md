# Imagine K–12 rollout on the L4

On December 28, 2026 at 23:53 UTC, [Imagine](https://demo.edugraph.io) released the browser build for the [K–12 Q4_K_M model](https://huggingface.co/christian-bick/EduGraph-Classifier-Qwen3.8-27B-GGUF/tree/279e5f24ec21065a4fbbba9605bd339c0029062e). Both Cloud Run services in `europe-west4` had already moved to 100% K–12 default traffic. The [release receipt](../../../experiments/imagine-k12-promotion-20261228.json) pins the images, contracts, input hashes, raw predictions, timing and rollback targets.

| Component | Production identity | Source |
| --- | --- | --- |
| L4 predictor | `edugraph-predict-k12-279e5f24` | [Classifier build](https://github.com/christian-bick/edugraph-classify/commit/6ee8f9dcc700cb12ec20798a395d9791fd98cf04) |
| Public API | `imagine-server-k12-613f7fa` | [Imagine server](https://github.com/christian-bick/imagine-server/commit/613f7fa1c84cac234112865c6efc3e6ea2c0a3f5) |
| Firebase Hosting | `ba025d20f72f1e49` | [Imagine web](https://github.com/christian-bick/imagine-web/commit/642452e758ddbfa5db082ad63dc278498dbffb19) |

## What changed

The [L4 image](../../../containers/gcp-gguf-inference/k12.md) includes the BF16 projector, FP32 head and pinned preprocessing controls. The first build fetched incompatible assets for the unused llama.cpp UI. The release build compiled the pinned server offline without those assets. The backend uses `qwen38_gguf_k12_v1` and `edugraph_v040`. Its ontology matched the independent digest for 961 areas, 433 scopes and 130 abilities.

The tagged backend and predictor started with zero default traffic. After the API and local browser checks, the backend switched first because it already called the tagged K–12 predictor. The private predictor default followed. Chrome then verified the built-in addition image and pinned Grade 7 upload on a Firebase preview against the public API. The same Hosting version went live. Both uploads returned identical labels on the live site. The checks covered visible labels, session storage, the model link and browser errors. The served JavaScript hash matched the preview. The temporary channel was removed.

## Raw and assessed results

The [H100 comparison](2026-12-13-k12-gguf-validation.md) remains the full validation measurement of 1,139/1,362 assessed sets. The L4 checks exercised three images against the [local integration](2026-12-13-k12-imagine-local.md) and H100 evidence.

| Input | L4 response | Assessment |
| --- | --- | --- |
| Grade 7 rational properties | 3 areas, 9 scopes and 2 abilities, including `InverseElement` | All 14 raw labels matched both references. The assessed set was exact. |
| Worked geometry definition | 3 areas, 58 scopes and 2 abilities | All five assessed labels were exact. No scope was assessed for this image. |
| Built-in addition JPEG | 1 area, 13 scopes and 1 ability | `Addition` appeared and every URI resolved. This example has no validation gold. |

The first geometry check failed its raw comparison. The CPU returned 60 scopes and the H100 returned 61. The L4 omitted `MultipleDigitLargestOperand` and `NumbersSmaller1000000` relative to the CPU, and also `CommonNumerator` relative to the H100. Their H100 scores were 0.5016, 0.5176 and 0.5030 respectively, close to the 0.5 threshold. The API does not expose L4 scores. A second tagged check and the public check reproduced the first L4 response byte for byte. All differences were outside the assessed set. No inference mask was applied.

## Runtime and rollback

Cloud Run measured 110 seconds for predictor startup. Seven GPU memory samples reached 17.18 GiB. Sampling can miss transient peaks. All 14 classification calls returned HTTP 200 on both services. The six expected 503s came from probes of disabled search routes. The warm public Grade 7 request took 0.81 seconds. Overlapping addition and geometry uploads took 8.96 and 9.71 seconds. One instance handled one request at a time. This bounded check does not establish sustained throughput.

The paired backend `imagine-server-k6-27374a7` passed a pinned K–6 upload through `edugraph-predict-k6-140480b1` before cutover. It can reach K–6 independently. The former default `imagine-server-k6-default-27374a7` uses the untagged predictor, so restore the private predictor first if reverting to that backend. Restore Hosting version `1df2038228449e23` with the matching API and repeat the K–6 checks. The rollback review point is December 30 at 00:00 UTC. No deletion was scheduled.
