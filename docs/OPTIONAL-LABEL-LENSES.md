# Optional-lens supervision

## Decision and upstream identity

The classifier uses dataset **v0.37.0-02**, its published `label-lenses.json`, and
ontology **0.37.0**. Lenses control training and evaluation supervision only.
Inference takes one task image and returns the existing JSON object with sorted
`areas`, `scopes`, and `abilities` arrays. There is no lens query parameter.

| Input | Immutable identity |
|---|---|
| Hugging Face dataset | `christian-bick/edugraph-exercises` |
| Dataset revision | `79de01d322c3d4090c0bfb901003bb6311418447` |
| Dataset source commit | `81625da4c9df9909a1e213c917597fa833466823` |
| Catalog SHA-256 | `a464d009cc98accbc8a55daf0512b3a888f98c224b99fe7955ee5afe2ecdb439` |
| Upstream lens policy hash | `c0365efc1ac19049892b9b11cd327cd350b694c1b0fb509575c3d8b72f648913` |

The catalog contains 12 disjoint families with 101 eligible members. Membership
comes from the released artifact, not local ancestor traversal or domain rules.
The policy hash is upstream provenance; it cannot be recomputed from membership
alone. The sidecar's `dataset.revision` is the release tag; the download revision
is the separate immutable Hugging Face commit above.

## Supervision by example

Any gold label in a lens makes its **entire family** supervised for that image.
The supplied family is complete and precise. An absent family is unobserved.
All eligible labels outside the catalog remain supervised on every image.

| Gold annotation | Training and scored evaluation |
|---|---|
| `Addition`, `ThreeOperands`, no range labels | Reward `Addition` and `ThreeOperands`; penalize alternative operand counts and other incorrect unlensed labels. Ignore every range prediction. |
| `Triangle`, no operand-count labels | Train the unlensed labels. Neither reward nor penalize any operand-count prediction. |
| Geometry with `ThreeOperands` | Supervise the complete operand-count family just as in arithmetic. |
| Dividend-width label, no divisor-width label | Supervise dividend width; leave divisor width unobserved. These are separate families. |

Predictions never activate supervision. Dataset coverage requirements for
arithmetic and intuitive mathematics remain upstream; they are not loss masks.
No ontology closure, ancestor pruning, forced cardinality, or conflict repair
changes an explicit gold or predicted set.

## Single-pass model

`masked_multilabel_v1` uses the final prompt-token representation of the Qwen
multimodal backbone and a trainable linear label head. Each eligible ontology
label has one fixed, versioned output column. The model sees the image and fixed
prompt, never gold labels, active-lens IDs, or a teacher-forced JSON completion.
Language LoRA adapters and the head train; vision, the multimodal bridge and
the language vocabulary head stay frozen. The vocabulary head is bypassed.

For label `j`, `y[j]` is its gold presence and `m[j]` is one for an unlensed
label or a member of a gold-active family. The data objective is:

```
sum(BCEWithLogits(score[j], y[j]) for observed labels j)
----------------------------------------------------
              number of observed labels
```

Accumulation normalizes over observed labels across the actual image batch,
including a short final batch. Masked entries are selected out before computing
the loss. Their logits receive zero data-loss gradient. Shared backbone weights
can still transfer learning between examples; a mask does not freeze shared
parameters. No family balancing or positive-class weighting is implicit.

Inference evaluates every output column in one forward pass. Independent sigmoid
scores at or above the pinned threshold become labels, grouped by the pinned
ontology dimension. The initial threshold is **0.5**; it is an uncalibrated
starting policy, not an accuracy claim. Empty arrays are valid. Broad, extra or
conflicting labels are not silently repaired.

## Evaluation and compatibility

Exact-set match and all label metrics project predictions onto the labels
supervised for that reference image. Errors confined to an inactive family do
not affect the scored validity gate. Raw predictions, raw validity findings,
unmasked diagnostics and head probabilities remain available separately.
Checkpoint selection uses masked exact-set match, then masked F1. Historical
recipes without a catalog retain their original evaluation report and SFT path.

Byte-identical images are annotation conflicts only if their unlensed sets
disagree or a jointly annotated lens disagrees. Compatible partial annotations
are retained independently; gold sets are never merged or rewritten.

The catalog, ordered output policy, threshold, prompt, ontology snapshot and
runtime are bound into preparation and resume identities. Both adapter and head
weights must travel together. The old GGUF/text-generation export and benchmark
paths reject multilabel checkpoints: exporting only the language adapter would
discard the classifier. Serving the new head requires its dedicated inference
loader; existing production deployment is unchanged.

## Validation boundary

Local verification must cover zero inactive-logit gradients, active-family
positive and negative gradients, independent operand roles, complete vocabulary
mapping, one-pass inference without gold or lens input, optimizer/head recovery,
masked checkpoint selection, and provenance tampering. Released metadata is
validated without changing official splits or labels.

Presence-based annotation supplies no verified-empty examples for an absent
lens. It therefore cannot teach that an entire lens is inapplicable. Scores for
unobserved families need their own evaluation evidence; they cannot be called
correct merely because masked metrics ignore them. The dataset also retains
documented range advisories and uncertain VQA judgments. Local correctness tests
do not establish model accuracy, GPU fit, throughput, or serving parity. Those
require a separately authorized training and deployment exercise.
