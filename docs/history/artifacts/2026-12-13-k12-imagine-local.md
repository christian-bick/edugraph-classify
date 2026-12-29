# December 13, 2026 · K–12 GGUF publication and local Imagine verification

The [Q4_K_M release](https://huggingface.co/christian-bick/EduGraph-Classifier-Qwen3.8-27B-GGUF/tree/279e5f24ec21065a4fbbba9605bd339c0029062e) succeeded the K–6 model in the same repository under tag `k12-v1`. On the [matched H100 validation](2026-12-13-k12-gguf-validation.md), Q4_K_M used 18.12 GiB of peak GPU memory versus 50.69 GiB for BF16, with six fewer exact matches. The smaller model was chosen for the Imagine integration. Production traffic stayed on K–6.

The [publication receipt](../../../experiments/hf-gguf-publication-qwen38-27b-k12-v1.json) records anonymous verification of the tag, 26 Git files and five large files by digest and size. Hugging Face added a large-file rule for the tokenizer. The [prior K–6 revision](https://huggingface.co/christian-bick/EduGraph-Classifier-Qwen3.8-27B-GGUF/tree/140480b1d3893f0fb678a6f2d0f92103a60a936b) retained its original file inventory. The separate adapter repository and its maintained card were unchanged.

## What ran locally

The [integration receipt](../../../experiments/imagine-k12-local-20261213.json) pins the three source commits, Windows CPU binary, image hashes, model revision and ontology. The [predictor](../../model-to-production.md#serve-k12-to-imagine) checked the local files against the public release. The backend used `qwen38_gguf_k12_v1` with ontology 0.40.0. Chrome ran the K–12 web build against that local backend.

| Released image | Path exercised | Observed result |
| --- | --- | --- |
| Grade 7 rational properties question | Chrome upload through `/classify`, Q4_K_M, FP32 head and `/ontology` | HTTP 200. All 14 raw labels matched the H100 output. Chrome displayed the correct names under all three dimensions, including Inverse Element. The predictor used 242 prompt tokens. |
| High school geometry solution | Direct CPU inference and Imagine API | All 65 local labels reached the correct ontology URIs. The predictor used 258 prompt tokens. Both CPU and H100 matched the five assessed labels. |

Both requests used zero generated tokens. The geometry image had no gold scopes. The CPU returned 60 unassessed scopes and the H100 returned 61. The only raw difference was `CommonNumerator`, which scored 0.4634 locally and 0.5030 on the H100. These scores straddle the 0.5 threshold. The difference was present before URI mapping. The application preserves all predictions, including unassessed ones.

## Coverage and limits

The new validator accepted all 1,362 saved outputs from each GGUF precision. The previous validator rejected 281 Q4_K_M and 275 BF16 responses. On all 1,362 images the lossless backend transport followed by the classifier’s JPEG render produced identical bytes to rendering directly. The backend resolved all 1,340 eligible labels in an ontology with 961 areas, 433 scopes and 130 abilities.

These are full-split response and rendering checks plus two real inference cases. Only the Grade 7 case went through Chrome. Docker Buildx checked the image definition. The [December 28 rollout](2026-12-28-imagine-k12-rollout.md) records the subsequent L4 build, hosted checks and traffic switch.
