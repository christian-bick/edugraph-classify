# Imagine 27B rollout, October 6–22, 2026

Imagine deployed the Qwen3.8-27B Q4_K_M GGUF and its BF16 vision projector from Hub revision `477e3caf32eced2a9e002ead1edccc9a5c458f0c`. Hugging Face publication completed October 6 under Apache-2.0. On the shared 64-image selection cohort, the source NF4-plus-adapter checkpoint scored 43 exact sets, merged BF16 scored 40, and the deployed GGUF scored 37. The separate 181/250 final assessment measured the source checkpoint. [Release recipe and benchmark pins](../../../experiments/hf-gguf-release-qwen38-27b-v1.json) · [Publication receipt and file hashes](../../../experiments/hf-gguf-publication-qwen38-27b-v1.json)

## October 6 · Predictor and application canaries

Cloud Run imported the predictor image in 707 seconds. The private L4 revision `edugraph-predict-00006-nej` returned the five expected labels for a pinned angle-arithmetic image. The smoke harness retained parsed labels and usage. The 64-case benchmark archive retains raw responses. [Build, image digest and predictor smoke receipt](../../../experiments/imagine-gguf-gcp-canary-20261006.json)

The first tagged backend also passed the angle image, but the web’s 1,495 × 1,920 built-in addition example produced 2,933 input tokens against a 2,048-token context and returned HTTP 502. The corrected backend capped the longest side at 1,024 pixels before JPEG encoding. The same upload then used 820 prompt tokens and returned HTTP 200. All 64 benchmark images were already below the cap. [First backend canary and resize diagnostic](../../../experiments/imagine-backend-classification-canary-20261006.json) · [Corrected backend and browser smoke](../../../experiments/imagine-backend-classification-canary-v2-20261006.json)

## October 7 · Tagged web release

In the GGUF reference round, 88 of 126 distinct predicted identifiers were absent from the 4B application's v0.5.0 ontology. Every image had at least one such identifier. The replacement backend used ontology v0.30.0, which covered all 680 schema labels, and disabled the old embedding-backed search. [Original identifier comparison at the rollout commit](https://github.com/christian-bick/edugraph-classify/blob/9412a3a0ad2966cb73ee8023a979798103c013b7/docs/IMAGINE-BASELINE-PROMOTION-20261007.md#serving-and-application-contract)

The live classification-only web version `38068e44e1c57937` sent uploads through backend tag `qwen38-classify-v2` and private predictor tag `qwen38-canary`. Both tags received browser requests while the old 4B revisions retained 100% of untagged traffic. The built-in example and pinned validation image returned HTTP 200. The custom domain also returned the expected five ontology URIs for the validation image. The browser hid Find Similar. These checks exercised application compatibility. [Tagged release receipt, source commits and browser results](../../../experiments/imagine-classification-only-live-release-20261007.json)

## October 22 · Default routes and cleanup

Backend `imagine-server-27b-default-d8813a5` and private predictor `edugraph-predict-00006-nej` each took 100% of default traffic. The backend called the untagged private predictor. Firebase promoted the exact tested preview version, `5478bb45b1ea67b5`, to the live custom domain. Both uploads passed there through the untagged public API. The final inventory confirmed removal of the 4B traffic tags, revisions and live model objects, and retained the 27B canary and unrelated Gemini images. [Default cutover, hosted checks and final inventory](../../../experiments/imagine-27b-default-cutover-20261022.json)

The October 26 K–6 rollout superseded these default revisions and Hosting version. [K–6 rollout and receipt](2026-10-26-imagine-k6-rollout.md)
