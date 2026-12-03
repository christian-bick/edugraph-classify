# Fourth masked multilabel epoch: controlled A40 continuation

The user authorized one further epoch on the A40 with identical settings,
followed by comparison against epoch three, especially remaining scope errors
and regressions.

**Completed and verified; epoch 4 is selected.** The run launched on December 2
and completed at 03:36:55 UTC / 04:36:55 Madrid on December 3. Exactness improved
95/128 to 99/128; Scope discrepancies fell 46 to 41. The Pod is absent and the
estimated GPU plus running-disk cost is $2.90. See the
[completed comparison](RUNPOD-MULTILABEL-EPOCH4-20261202.md).

## Experiment and budget

The [recipe](../experiments/edugraph-20261202-qwen38-27b-multilabel-epoch4-v1.json)
changes only run ID and total epochs from the third-epoch recipe. It restores
step 2988 and adds 996 updates, ending at step 3984. Dataset v0.37.0-02,
ontology 0.37.0, model revision, optional-lens masks, threshold 0.5, rank 8,
microbatch 1, effective batch 4 and constant LR 1e-4 remain unchanged.
The 3,982 training, 128 selection and 16 training-diagnostic images are identical.
The reserved 774-image final assessment remains excluded.

Use one Secure A40 48GB, minimum usable VRAM 45GiB, host RAM 48GB and eight
vCPUs, 30GB container disk and 140GB volume, no public IP or ports. A read-only
inventory check at 22:49:32 UTC on December 2 found a low-stock $0.59/hour offer
with 50GB host RAM and nine vCPUs. Recheck availability and the retained $0.60
GPU/hour ceiling immediately before creation. Do not substitute another GPU.

Retain the six-hour worker limit. At $0.59/hour plus $0.024/hour running disk,
that interval estimates $3.684; at the GPU ceiling, $3.744. Epoch three took
4h54m and cost approximately $3.01 including running disk. These estimates
exclude pre-worker provisioning, stopped-volume storage, GCS and taxes and are
not hard billing caps. Checkpoint every 50 updates; terminate on success.
An independent local backup stop guard will use allocation time plus 6h15m.

## Immutable continuation provenance

- Run: `edugraph-20261202-qwen38-27b-multilabel-epoch4-v1`.
- Original source: `191a1b2abf1f5d96f16a42bd92ce16d0ef497104`.
- Trainer image: `ghcr.io/christian-bick/edugraph-classify-trainer@sha256:1fd84cde7f6072f32a9b8e55523f9c6606ca0074cf141114c7fdfb76f33aa75e`.
- Parent run: `edugraph-20261202-qwen38-27b-multilabel-epoch3-v1`.
- Parent continuation SHA-256: `3174e8a7305a8fc99558cc76c02bee61e56f4832c657099498f84f627e9a52f7`.
- Resume identity: `f143e752932e071119b10e49b1ef2bdf79097ed678742069bce6804d6d61ce9e`.
- Prepared manifest SHA-256: `622768ccfcc9774e0cc7fd1467abd9718633057cfad34489e8b30ab163c44c7d`.
- Prepared archive SHA-256: `c5ae2c2e2caa75379e4bd27e71f35e92b6339b53d210eca0e4ae93839b22d72e` (170,844,160 bytes).

Preparation ran on the original clean source and restored the feature branch.
All 4,110 examples, 4,113 cached inputs and the parent archive were hash-verified.
All 4,128 nonrecipe prepared files match epoch three. Independent review passed.
Resume restores adapters, label head, AdamW, RNG and data position. Parent state
is epoch 3, offset 0, step 2988, phase final; selected epoch 3, stale epochs 0.
Operational helpers and sanitized receipts live under ignored
`temp/multilabel-epoch4/`, with prepared inputs in `runs/<run-id>/`.

## Comparison and acceptance

Compare actual epoch-four predictions with epoch three, even if the existing
exact-set/F1 selection rule retains epoch three. Verify model and continuation
hashes, tensors, optimizer state, immutable inherited reports and cohort identity.
Do not change labels, thresholds, training settings or inference behavior.

Epoch three achieved 95/128 exact sets, micro F1 98.16115%, Scope exact 98/128,
range exact 94/111, question range 48/57 and solution range 46/54. Its 33
nonexact images contain 55 discrepancies: 46 Scope, six Area and three Ability.
Twenty-two images have exactly one discrepancy. The range and number-kind
families account for 33/55 discrepancies; affected-image counts overlap.

Use [lens diagnostics](LENS-DIAGNOSTICS.md) to report paired recoveries and
regressions, residual missing/extra labels, question/solution lower and upper
bounds, operand roles, number kinds, zero, rare-label recall and unscored
emissions. Unscored emissions remain unassessed. Track V010 task-demand
boundaries, V042/V046 confident upper-bound regressions, V114 divisor width,
and V121 fraction categories. Keep V104 gold unchanged; its explicit centimeter
unit remains a separate annotation-contract review candidate.

Recompute held-out masked BCE/Brier and positive-only BCE from saved scores,
alongside the small 16-image training diagnostic. Epoch-three aggregate held-out
loss improved, but positive-only BCE worsened through V042/V046; track whether
this improves or broadens. These metrics do not establish internal reasoning,
calibrated confidence or a reliable generalization gap on their own.

Collection must wait for a boolean durable completion marker, never a numeric
prediction counter. If the Pod disappears before one status read succeeds,
retry completion reads for a bounded interval. Observe Pod absence independently
of artifact verification success, retain original errors, record first-absence
cost bounds and cancel the local backup guard after verified absence.
This run authorizes neither further epochs, deployment nor final assessment.

## Launch record

Pod `vojogbrp6hlm38` was allocated at 22:53:52.779 UTC / 23:53:52.779 Madrid
on December 2, 2026, on Secure A40 at $0.59/GPU-hour, with 50GB host RAM and
nine vCPUs. Normal stage, render, resume verification and launch ran from the
original clean training source, then restored `codex/optional-label-lenses`.
The successful receipt is `runs/<run-id>/pod-launch.json`; the allocation and
operational records are in `temp/multilabel-epoch4/`.

The local read-only monitor started at 22:54:42 UTC. The independent backup stop
guard was armed for **December 3, 05:08:52.779 UTC / 06:08:52.779 Madrid**, exactly
6h15m after allocation. It validates this exact Pod, run name and trainer image,
and cannot create, restart or terminate Pods. The worker independently retains
its six-hour watchdog and automatic termination after publishing successful
completion. Local monitoring requires this workstation to remain running.

Independent offline reviews passed: 20 timing checks, 32 collector checks and
prelaunch verification of settings, archive, source and all prepared input hashes.
The collector validates durable completion, downloads and verifies artifacts,
compares actual epoch-four scores and residual scope errors, records automatic
Pod removal and timing, and performs no additional inference. Predictions and
gold remained unchanged; verified results are in the completed comparison.

The model became ready at **23:02:26 UTC / 00:02:26 Madrid on December 3**
(UTC date December 2). The first resumed optimizer update was step **2989** at
23:02:45 UTC, taking 16.05 seconds. The worker reported 65,077,535 trainable
parameters and zero trainable vision or bridge parameters, matching epoch three.
The tested collector completed artifact verification and paired comparisons successfully.
All 19 artifact/comparison check groups also passed, including full scope and
saved-probability report writing. These are preparation checks, not run results.

Final collection confirmed REST404 and GraphQL Pod absence. The local backup
guard was cancelled at 03:42:23 UTC on December 3; monitor and collector exited.
No reserved final-assessment images or deployment were accessed.
