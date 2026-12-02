# Third masked multilabel epoch: A40 continuation

**Completed and verified; epoch 3 is selected.** The user authorized a third
epoch using the previous, more cost-efficient GPU setup on December 2, 2026.
It finished at 21:17:59 UTC / 22:17:59 Madrid, with 95/128 exact scored sets and
98.16% F1. The Pod is absent; the observed GPU plus running-disk estimate is
$3.01. See the [completed comparison](RUNPOD-MULTILABEL-EPOCH3-20261202.md).
This continues the [verified second epoch](RUNPOD-MULTILABEL-EPOCH2-20261202.md)
on one Runpod Secure **A40 48GB**, retaining the existing training objective.

## Experiment and cost

The [recipe](../experiments/edugraph-20261202-qwen38-27b-multilabel-epoch3-v1.json)
sets total epochs to **3**, adding **996 optimizer updates** from step **1992**
to **2988**. Dataset v0.37.0-02, ontology 0.37.0, model revision, masks,
threshold 0.5, rank 8, microbatch 1, effective batch 4 and constant LR 1e-4 remain
unchanged. The 3,982 training, 128 selection and 16 training-diagnostic images
are identical. The 774-image final assessment remains excluded.

A live read-only Secure inventory check at **16:22 UTC / 17:22 Madrid** returned
an A40 offer at **$0.59/hour**, 50GB host RAM and nine vCPUs, with low stock.
The prior A40 epoch took about 4h52m and cost approximately $2.99 including
running disk. A six-hour worker allowance was selected for operational headroom;
it estimates **$3.684** at the quoted rate including $0.024/hour running disk,
or **$3.744** at the retained $0.60 GPU/hour ceiling. These are estimates,
excluding pre-worker allocation, stopped-volume storage, GCS and taxes.

The request requires Secure Cloud, one A40, minimum usable VRAM45GiB, host RAM48GB
and eight vCPUs, a 30GB container disk and 140GB volume, no public IP or ports.
Checkpoints publish every 50 updates; successful completion terminates the Pod.
The six-hour worker watchdog stops compute on expiry and may require replay
from the latest durable checkpoint. It is not a hard total billing cap.

## Continuation provenance and verification

Resume restores current adapters, classifier head, AdamW, RNG and data position
from epoch 2, offset 0, step 1992. At resume, the inherited best epoch was 2; selection
continues to use exact-set match, then F1. Epoch-three predictions must be
compared even if epoch two remains selected.

- Run: `edugraph-20261202-qwen38-27b-multilabel-epoch3-v1`.
- Original source: `191a1b2abf1f5d96f16a42bd92ce16d0ef497104`.
- Image: `ghcr.io/christian-bick/edugraph-classify-trainer@sha256:1fd84cde7f6072f32a9b8e55523f9c6606ca0074cf141114c7fdfb76f33aa75e`.
- Parent continuation SHA-256: `cc374a3f43cb556632587d28cecf3d7b54585a09069dd8f736df8148bb031ab9`.
- Resume identity: `f143e752932e071119b10e49b1ef2bdf79097ed678742069bce6804d6d61ce9e`.
- Prepared manifest SHA-256: `e27820a4eb1b9f49bc5016c67efbaad90e654af18cf517d15c8ba4276fb8ff5d`.
- Prepared archive SHA-256: `b6cdfdecc517b0130ae4f877818c735f19a98e6cc7d3596344e9c4f5790462d3` (170,844,160 bytes).

Preparation used the original clean source and restored the feature branch.
All 4,110 examples and 4,113 cached input resources were hash-verified; every
prepared file except the recipe matches the preceding epochs. The parent
checkpoint archive was independently hashed and compatibility passed. Its
manifest is semantically identical to the epoch-two recovery manifest, with a
different file hash due to serialization. No checkpoint migration is involved.
Operational helpers and sanitized receipts are under ignored
`temp/multilabel-epoch3/`; prepared inputs are under `runs/<run-id>/`.

## Launch record

Pod `ygdy5u3d7a7lai` was created at **16:24:57 UTC / 17:24:57 Madrid** on
December 2, 2026, at **$0.59/GPU-hour**, with 50GB host RAM and nine vCPUs.
The request uses the exact prepared manifest and continuation reference above.
Normal staging, resume verification and launch ran from the original clean
training source; `codex/optional-label-lenses` was restored afterward.
The launch journal is `runs/<run-id>/pod-launch.json`.

A read-only monitor records startup, optimizer events, checkpoints and completion.
The worker has its six-hour watchdog; an independent backup guard is restricted
to this exact Pod and image and may only stop compute at **22:39:57 UTC /
23:39:57 Madrid** (six hours plus fifteen minutes from allocation). It cannot
create, restart or terminate Pods. Successful completion should terminate the
Pod before either deadline. Model loading completed at 16:34:31 UTC, and optimizer steps resumed at 1993.
The worker reported 65,077,535 trainable parameters and zero trainable vision
or bridge parameters. The first durable third-epoch checkpoint was published
at step 2000, at 16:37:25 UTC. Training reached step 2988 and the final
artifacts and metrics subsequently passed verification.

The local collection workflow waits for the durable completion marker, downloads
and verifies the model and continuation archives, then reproduces metrics and
compares actual epoch-three predictions with both earlier epochs. Its offline
fixtures passed, including retention of epoch two if epoch three is worse.
The collector also checks automatic Pod removal and records observed timing and
cost. It creates no further Pods, performs no inference and accesses no reserved
final-assessment images. Local monitor/collection processes require this
workstation to remain running; the cloud worker's completion action and timer
operate independently.

The first collection attempt started early because it treated a prediction
counter as boolean completion. The downloader rejected the absent marker; the
collector was corrected and rerun successfully after actual completion.
Training and automatic termination were unaffected. The final model and
continuation hashes, full diagnostics and lifecycle evidence are recorded in
the [completed run report](RUNPOD-MULTILABEL-EPOCH3-20261202.md). The obsolete
local backup stop guard was cancelled after verified Pod absence.

## Readout

Use [lens diagnostics](LENS-DIAGNOSTICS.md) on the actual third-epoch outputs,
comparing epochs one, two and three on identical image IDs. Epoch two achieved
83/128 exact sets, F1 97.63%, range91/111, question range44/57 and solution
range47/54. Track lower/upper bounds, omissions, redundant labels, reviewed
missing-value cases, rare labels, per-lens regressions and unscored emissions.
Unscored emissions remain unassessed. Record A40 runtime and actual allocation
cost, verify artifact hashes/tensors/metrics and confirm Pod removal. This run
does not authorize deployment or final-assessment evaluation.
