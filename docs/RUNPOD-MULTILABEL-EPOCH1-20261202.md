# First masked multilabel epoch, 2026-12-02

**Completed and independently verified.** One epoch over all 3,982 training
images finished with **996 optimizer updates**. Selection validation achieved
**37.5% exact-set match (48/128)** and **94.67% label F1** under the agreed lens
mask. Model and continuation artifacts are verified in GCS. The Pod terminated
automatically; separate GraphQL and REST v2 reads confirmed it was absent.
No deployment or model promotion occurred.

The user authorized one epoch. This run uses the
[single-pass masked multilabel design](OPTIONAL-LABEL-LENSES.md), dataset
**v0.37.0-02** and ontology **0.37.0**. It initialized a new head and language
adapters from the pinned base model. The baseline below is the newly initialized
head, not the deployed generative classifier.
[W&B run](https://wandb.ai/edugraph-io/edugraph-classify/runs/edugraph-20261202-qwen38-27b-multilabel-epoch1-v1).

## Verified results

Every baseline and epoch metric dictionary was reproduced locally from the
exported probabilities, JSON predictions and original prepared examples. The
threshold stayed at **0.5**. Labels outside the lens catalog are always scored;
gold presence activates all positive and negative decisions within a lens.
Inactive-lens predictions are retained but unscored. No ancestor pruning,
threshold search or gold-label changes were applied.

| Phase and cohort | Images | Exact sets | Precision | Recall | Micro F1 |
|---|---:|---:|---:|---:|---:|
| New-head baseline, selection | 128 | 0/128 (0.00%) | 1.24% | 66.60% | 2.44% |
| Epoch 1, selection | 128 | 48/128 (37.50%) | 96.86% | 92.59% | 94.67% |
| Epoch 1, training diagnostic | 16 | 7/16 (43.75%) | 96.51% | 93.26% | 94.86% |

Epoch 1 is selected. Validation has **1,386 correct labels, 111 missing and
45 extra**, with zero invalid JSON outputs. The **774 reserved final-assessment
images were not evaluated**. These selection results do not establish accuracy
on the final assessment or in production. Continuation must retain this cohort policy;
final assessment is a later, separate action.

| Selection dimension | Exact sets | Micro F1 |
|---|---:|---:|
| Abilities | 115/128 | 95.45% |
| Areas | 107/128 | 94.32% |
| Scopes | 66/128 | 94.62% |

Question views achieved 21/64 exact and 94.36% F1; solution views achieved
27/64 exact and 95.00% F1.

| Annotated lens | Exact active images | Micro F1 | Missing / extra labels |
|---|---:|---:|---:|
| `base` | 108/108 | 100.00% | 0 / 0 |
| `dividendDigits` | 1/1 | 100.00% | 0 / 0 |
| `divisorDigits` | 4/4 | 100.00% | 0 / 0 |
| `largestOperandDigits` | 38/42 | 95.00% | 4 / 0 |
| `numberKind` | 114/121 | 93.68% | 14 / 3 |
| `numberRepresentation` | 101/101 | 100.00% | 0 / 0 |
| `operandCount` | 86/86 | 100.00% | 0 / 0 |
| `range` | 70/111 | 78.70% | 38 / 21 |
| `referenceFrames` | 8/8 | 100.00% | 0 / 0 |
| `sign` | 111/111 | 100.00% | 0 / 0 |
| `smallestOperandDigits` | 34/40 | 87.18% | 6 / 4 |
| `zero` | 105/109 | 97.22% | 4 / 2 |

Small divisor, dividend and reference-frame cohorts cannot support broad
accuracy claims. Labels with 1–4 training positives have only **3/13 recall**;
labels with at least 20 training positives have **1,360/1,449 recall (93.86%)**.

Of the 80 nonexact images, 40 have one label error and another 20 have two.
Range contributes **59 discrepancies across 41 images**; **25 images are
otherwise exact**. Smallest-operand width and number-kind errors are the next
useful review targets. For example, `TwoDigitSmallestOperand` is missing in five
of seven gold occurrences, with four replaced by `SingleDigitSmallestOperand`.
These are discrepancies against the release: inspect actual tasks and annotation
contracts before attributing every discrepancy to the model.

**Unannotated lenses remain unassessed.** All 128 selection images have at least
one inactive-lens prediction, totaling **687 unscored labels**. Of these, 259 are
dividend/divisor width labels and 121 are reference-frame labels. The raw
unmasked comparison is retained, but incomplete gold makes it unsuitable as an
accuracy measure. The masked scores above do not establish correctness for
every emitted label. Applicability and transfer require explicitly annotated
examples; this run adds no inference filter or lens API.

## Runtime and recovery

Secure A40 Pod `k8fg60isalzrrf` had 50 GB host RAM and nine vCPUs at
**$0.59/hour**. It was created at **00:00:25 UTC / 01:00:25 Madrid time** and
reported completion at **04:51:51 UTC / 05:51:51 Madrid time** on December 2.
Termination was observed by **04:52:29 UTC**, about **4 hours 52 minutes** after
allocation. Compute plus the configured $0.024/hour running-disk allowance is
approximately **$2.99** to that observation. This is an estimate, not an invoice;
it excludes GCS storage, egress and taxes. The forecast was six hours / $3.684,
with a $10 estimate guard, $0.60/hour GPU ceiling and twelve-hour worker watchdog.

The longest training prompt, **2,691 tokens**, passed a training-mode forward and
backward probe without an optimizer update. Peak PyTorch allocation was
**28.47 GiB during preflight** and **29.08 GiB during training**. Runtime and
downloaded tensors confirm **58,363,904 language-adapter parameters** plus
**6,713,631 head parameters**, with zero trainable vision/bridge parameters.

The step-50 checkpoint was downloaded during the run and passed recovery checks.
Final verification checked archive hashes and extracted files, the FP32 head
shape (1,311 × 5,120), matching current/best/selected weights, all **994 finite
AdamW states at step 996**, Python/CPU RNG restoration and CUDA RNG presence.
Continuation is epoch 1, offset 0, phase `final`. A new run with two total epochs
passes the same-code/input recovery policy check. No second epoch or live CUDA
resume was executed.

Checkpoints were published at baseline, every 50 steps through 950, after epoch
evaluation and again before loading the selected adapter for export. No failure
or manual stop intervention was required. Local polling captured 894 of the
996 step events, including the first and last; it is not a complete timing
ledger. Completed step count is verified independently from the final checkpoint
and completion marker. Training ran from approximately **00:11:44 to 04:47:51
UTC**, including periodic checkpoint overhead.

## Pinned preparation and artifacts

- Run ID: `edugraph-20261202-qwen38-27b-multilabel-epoch1-v1`.
- [Recipe](../experiments/edugraph-20261202-qwen38-27b-multilabel-epoch1-v1.json), code commit `191a1b2abf1f5d96f16a42bd92ce16d0ef497104`.
- Image: `ghcr.io/christian-bick/edugraph-classify-trainer@sha256:1fd84cde7f6072f32a9b8e55523f9c6606ca0074cf141114c7fdfb76f33aa75e`.
- Dataset revision: `79de01d322c3d4090c0bfb901003bb6311418447`; source `81625da4c9df9909a1e213c917597fa833466823`.
- Model: `Qwen/Qwen3.8-27B`, revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.
- Lens-catalog SHA-256: `a464d009cc98accbc8a55daf0512b3a888f98c224b99fe7955ee5afe2ecdb439`.
- Lens-policy hash: `c0365efc1ac19049892b9b11cd327cd350b694c1b0fb509575c3d8b72f648913`.
- Preparation manifest SHA-256: `f3a6c40031b5619f00800e8f36814c88fd75b02483e460beee1b533450b82e32`.
- Lockfile SHA-256: `9ba5dc77b54a5b4b4c10ffa92a9dee07542aeff15374839b722951b8629fd27f`.

NF4 double quantization, BF16 computation, rank 8 / alpha 16, learning rate 1e-4,
effective batch four / microbatch one, gradient checkpointing and masked BCE
are pinned in the recipe. Inference uses one forward pass and the existing
`areas`, `scopes`, `abilities` JSON output.

Prelaunch checks passed **654 tests with 96.12% coverage**. The image passed
network-disabled imports, anonymous digest verification and a full offline Linux
replay of all **4,110 selected images**. Their fingerprints, supervision vectors
and hashes matched preparation. All **4,113 consumed release inputs** were
checked against immutable public hashes. No bytes cross training and selection
cohorts; three compatible duplicate training-image references are retained.
Runtime versions and the ontology snapshot matched the manifest.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| Prepared inputs | 170,844,160 | `6c2e4f780a99d83bcb4d65d336c87bc4bb2f66a9f756657a7f20c30375a1c6ea` |
| Continuation | 1,075,230,720 | `4db2159f0dc5a483041969e39a9034c27a624faaa00d61f61d96f9f3b473ddbf` |
| Model | 316,200,960 | `df5468ffb5a015b1690627928978ae3bbc5dae59be9c138900b0bf000d17f3b6` |

Under `gs://edugraph-classify/runpod/`, the input, selected model and continuation
archives are respectively `inputs/<run-id>/<sha256>.tar`,
`models/<run-id>/<sha256>.tar` and `checkpoints/<run-id>/<sha256>.tar`. The selected
model includes language adapters, classifier head, output policy, lens catalog,
processor, prompt/schema/template, manifest and raw prediction/metric reports.

The completion marker is `runs/<run-id>/completed.json`. Portable independent
verification, quality audit and runtime observations were published and read back
at `attempts/<run-id>/k8fg60isalzrrf/verified-result.json`. Downloaded archives,
extracted models and verification reports are also under ignored local
`reports/<run-id>/verified/`; launch/input records are under `runs/<run-id>/`.

The [completed image-level review](MULTILABEL-EPOCH1-EXAMPLE-REVIEW-20261202.md)
supports the released gold on all 25 range-only failures. Twelve representative
images also show a mixture of correct, incorrect and inapplicable unscored
division-role predictions, with two reference-frame judgments unresolved.
Training-support counts expose missing applicability feedback and a single-frame
label with 174 positives and no supervised negatives. These qualitative findings
do not change the official metrics or gold. Other operand-width and fraction-kind
discrepancies remain review targets. Saved continuation permits a later epoch
without losing optimizer state; this review does not authorize or launch it.
