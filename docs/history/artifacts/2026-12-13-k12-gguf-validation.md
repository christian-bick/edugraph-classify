# December 13, 2026 · K–12 GGUF validation on one H100 SXM

The [native adapter and head](2026-12-13-k12-baseline.md) matched 1,153 of 1,362 assessed label sets. BF16 GGUF matched 1,145 and Q4_K_M matched 1,139. All three produced valid K–12 outputs on every image. **The existing Imagine K–6 schema rejected 281 Q4_K_M responses in an offline check.** The public GGUF and application stayed on K–6.

## What changed on the same images

Both passes covered every official CCSS K–12 validation image once, including 681 questions and 681 worked solutions. This is the split used for model selection. No independent test set was reserved. The [evaluation rules](../../evaluation.md) assess all unlensed labels and every member of each family represented in the gold. The threshold remained 0.5 across all 1,340 outputs. No inference mask was applied.

| Route | Exact sets | Questions | Solutions | Micro precision | Micro recall | Micro-F1 | Macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved native NF4 + adapter | 1,153 (84.65%) | 566 | 587 | 99.22% | 98.42% | 98.82% | 95.42% |
| BF16 GGUF | 1,145 (84.07%) | 554 | 591 | 99.22% | 98.37% | 98.79% | 95.35% |
| Q4_K_M GGUF | 1,139 (83.63%) | 553 | 586 | 99.17% | 98.28% | 98.72% | 95.06% |

| Change | Newly exact | Lost exact | Images with assessed changes | Images with unassessed changes | Images with any change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native → BF16 | 12 | 20 | 69 | 764 | 791 |
| Native → Q4_K_M | 11 | 25 | 76 | 825 | 851 |
| BF16 → Q4_K_M | 7 | 13 | 51 | 677 | 696 |

Thirteen of the 14 net losses from native to Q4_K_M came from questions. Only the comparison between GGUFs holds the merged model, projector, renderer, FP32 head and llama.cpp runtime constant while changing language weight quantization. It accounts for six fewer exact matches. Moving from native to BF16 also changes base precision, adapter merging and runtime.

An image can have both assessed and unassessed changes. Between GGUFs, 26 assessed labels crossed the threshold upward and 30 downward. Another 843 crossed upward and 820 downward in unassessed families. Each route emitted unassessed labels on every image, so comparing the entire output with partial gold gave zero exact matches. These extra labels affect what users see even when their correctness is unknown. Canonicalization changed no scores.

## Runtime and replay

The [run receipt](../../../experiments/gguf-qwen38-27b-k12-v1-runpod.json) records the approved H100 SXM substitution for the unavailable PCIe in the [original recipe](../../../experiments/edugraph-20261213-qwen38-27b-k12-gguf-v1.json). One Secure Pod ran Q4_K_M first and BF16 second. The worker checked the [build](../../../experiments/gguf-qwen38-27b-k12-v1-local-smoke.json), image bytes, native prompt lengths and image spans. Each route used 622,712 prompt tokens and zero generated tokens.

| GGUF | Median | p95 | Peak GPU memory | Pass time |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M | 385 ms | 636 ms | 18.12 GiB | 637 s |
| BF16 | 286 ms | 464 ms | 50.69 GiB | 528 s |

Single-request latency covers prompt construction from the rendered input, pixel transport, the loopback embedding request and the head. Pass time includes startup, verification and output writes, excluding model download. These timings describe this H100 configuration. The native measurements came from a separate A40 run.

The Pod was absent from provider inventory 3,988 seconds after the launch request. At $4.39/hour that window implies **$4.86 estimated compute**, excluding storage and transfer. The invoice was not checked.

Follow the [offline comparison procedure](../../runpod-inference-benchmark.md#k12-preconverted-gguf-validation) with the receipt's hashes and prediction URIs. The native file and prepared directory come from the [release record](2026-12-13-k12-baseline.md#interpretation-and-replay). The receipt includes dimension and frequency results, probability shifts and the digest of the paired report. The generated report retains per-image assessments and lists recoveries and regressions by ID.

## Imagine compatibility

At Imagine server revision `f651c0810b13c365b4876adfa6c19dcf334f193f`, the `qwen38_gguf_k6_v1` profile uses ontology 0.31.0. Its schema lacks 80 areas and 13 scopes in the K–12 vocabulary. Passing each decoded raw response through `normalize_response` from `src/imagine/models/classification/benchmark_contract.py` with that profile's pinned test fixtures rejected 270 native, 275 BF16 and 281 Q4_K_M outputs. This check covered response validation only. The [serving plan](../../plan/k12-gguf.md) tracks the request path and ontology lookup.

The receipt’s `smoke_candidate` identifies a Grade 7 rational properties question with `InverseElement` in its gold. All three routes returned the same raw labels and matched the assessed set. The K–6 schema excludes that area, making this a useful check of K–12 support.
