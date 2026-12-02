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

The released metadata audit validates all **3,982 training and 902 validation
rows**, including their public schema, identifiers and declared lens conflicts.
The full eligible vocabulary has **1,311 columns**: 807 Areas, 387 Scopes and
117 Abilities. Training contains positives for 412 labels; **899 have no
positive examples**, including 32 catalog members. All columns receive some
supervision, so absent positive evidence must not be described as unobserved
training. The narrowest lens cohort is dividend digits: 16 training and two
validation images. All 283 labels appearing in validation also occur in training.

The initial recipe preserves every official training image and partitions
official validation into 128 checkpoint-selection and 774 final-assessment
images, with the existing byte-overlap checks. Public metadata has no supported
task-group identity, so this does not establish semantic independence. The
12-hour cost estimate and 24-hour execution limit are provisional configuration,
not measured hardware performance or authorization to launch.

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
do not establish model accuracy, GPU fit, throughput, or serving parity. The
[authorized first-epoch run](RUNPOD-MULTILABEL-EPOCH1-20261202.md) now records
measured GPU fit, learning, selection-validation scores and artifact recovery
checks. Serving parity and correctness on unannotated lenses remain unverified.

## Local workflow

```powershell
uv sync --locked --group training
uv run --no-sync edugraph-classify runpod check-config --config experiments/edugraph-20261202-qwen38-27b-multilabel-v1.json
uv run --no-sync edugraph-classify runpod prepare --config experiments/edugraph-20261202-qwen38-27b-multilabel-v1.json
```

Preparation requires a clean commit. It downloads public inputs locally,
validates catalog provenance before images, and records the supervision mask
through each rendering fingerprint. The generated `multilabel.json` fixes the
ordered label columns, dimensions, pooling, loss reduction and threshold. Do not
edit the threshold after checkpoint selection without a new recorded policy and
evaluation. Use the existing explicit staging/launch boundaries for any later
paid run; historical model metrics do not transfer to this new head.

After a selected model bundle has been produced and extracted locally:

```powershell
uv run --no-sync edugraph-classify multilabel predict --model-directory artifacts/selected-multilabel --image path/to/task.png
```

The dedicated loader validates the exported controls and matching head policy
before loading the backbone. The response is the same three-array JSON as
before. No lens ID, gold label or supervision mask is an inference input.
Retain the export bundle checksum to verify trained weight bytes; the original
preparation manifest pins inputs, not weights learned later. This command uses
the existing quantized CUDA backbone loading requirements. It does not create
cloud resources or deploy a service.

## Implementation acceptance

Implementation commit `f2efb4eb122daebecc934c9e4c20849b22ee9fc9` passes
**573 tests with 95.99% statement/branch coverage** and `uv build`. Tests include
a small real Qwen backbone with PEFT and gradient checkpointing, masked-logit
gradients, one-pass inference, exact head/adapter/optimizer recovery, masked
checkpoint selection, historical report compatibility, and every recipe and
artifact validation boundary. This was the local acceptance boundary; the later
27B CUDA/NF4 run is recorded separately below.

Full local preparation on that clean commit also passes with the real pinned
Qwen tokenizer and image processor. All **4,887 consumed inputs** (4,884 images,
two metadata files and the catalog) match Git blob or LFS content hashes from
the immutable Hugging Face revision. Locally cached images were accepted only
after matching those public hashes. The preparation consumes 163,590,170 source
bytes and preserves all official rows.

The resulting cohorts are 3,982 train, 128 selection and 774 final assessment.
No image bytes cross those cohorts. Three duplicate training-image references
are retained without conflicting supervised annotations. The longest encoded
image prompt is **2,691 tokens**, below the 4,096 limit; no completion tokens or
truncation are involved. Each image supervises 1,210–1,299 of the 1,311 columns.

Local evidence is stored under ignored `temp/multilabel-final-tests.log`,
`temp/multilabel-real-preparation.json`, `temp/multilabel-real-input-hashes.json`,
and `runs/edugraph-20261202-qwen38-27b-multilabel-v1/`. These are verification
artifacts for the implementation commit, not trained weights. Later commits,
including documentation updates, require fresh preparation before launching
because the existing launch contract binds the exact clean code commit.

That local acceptance phase performed no provider upload or paid training.
Subsequently, the user authorized one full training epoch. Commit
`191a1b2abf1f5d96f16a42bd92ce16d0ef497104` adds the Runpod REST v2 adapter,
longest-input forward/backward preflight and focused one-epoch recipe, and passes
**654 tests with 96.12% statement/branch coverage**. Fresh preparation and an
offline replay inside the published Linux image verify all 4,110 selected images.

The [completed run](RUNPOD-MULTILABEL-EPOCH1-20261202.md) trained all 3,982 images
for 996 updates. Selection validation achieved **48/128 exact sets (37.5%)** and
**94.67% micro F1** with threshold 0.5. The 774 final-assessment images were not
evaluated. Both selected weights and continuation state passed independent
verification, and the Pod terminated automatically. No model promotion or
deployment occurred. The selected adapter and head were reloaded before export;
their exported bytes were verified locally. A live CUDA resume from the completed
bundle was not executed.

The selection cohort also contains 687 emitted labels in unannotated lenses.
Their correctness is unassessed; they are neither successes nor errors under
this policy. The [example review](MULTILABEL-EPOCH1-EXAMPLE-REVIEW-20261202.md)
supports the gold on all 25 range-only failures and documents representative
unscored outputs. [Offline lens diagnostics](LENS-DIAGNOSTICS.md) now track
per-lens/view/bound/frequency statistics, supervision support and same-image
checkpoint regressions without changing training or official evaluation.
Other operand-width and number-kind discrepancies remain targeted review
candidates. Threshold tuning must use selection data and remain separate from
final assessment.
